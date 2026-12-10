"""Fixed-size RGB pages, GPU residency, and offline region caching.

Logical data is never compressed. Windows may deduplicate *requests*, not
the dataset. All byte ordering is preserved. CUDA work uses the caller's
current PyTorch stream; each returned batch owns its storage.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Iterable, Iterator

import numpy as np
import torch

PAGE_PIXELS = 1024
PAGE_BYTES = PAGE_PIXELS * 3
MIB = 1 << 20


def write_pixelmap(root: str | Path, documents: Iterable[str | bytes],
                   *, separator: bytes = b"\n\n") -> Path:
    """Write a new directory containing byte.bin and lengths.npy.

    Each input string is encoded as UTF-8. Bytes are preserved verbatim.
    Separators are inserted between documents; a page may split a UTF-8
    character. Concatenate valid bytes before decoding the complete stream.
    Only the final page is zero-padded.
    """
    root = Path(root)
    if not isinstance(separator, bytes):
        raise TypeError("separator must be bytes")
    root.mkdir(parents=True, exist_ok=False)
    lengths: list[int] = []
    pending = bytearray()

    try:
        with (root / "byte.bin").open("wb") as f:
            def feed(data: bytes) -> None:
                if pending:
                    n = min(PAGE_BYTES - len(pending), len(data))
                    pending.extend(data[:n])
                    data = data[n:]
                    if len(pending) == PAGE_BYTES:
                        f.write(pending)
                        lengths.append(PAGE_BYTES)
                        pending.clear()
                end = len(data) // PAGE_BYTES * PAGE_BYTES
                if end:
                    f.write(memoryview(data)[:end])
                    lengths.extend([PAGE_BYTES] * (end // PAGE_BYTES))
                pending.extend(data[end:])

            first = True
            for doc in documents:
                if not isinstance(doc, (str, bytes)):
                    raise TypeError("documents must contain str or bytes")
                if not first:
                    feed(separator)
                first = False
                feed(doc.encode("utf-8") if isinstance(doc, str) else doc)
            if pending:
                lengths.append(len(pending))
                f.write(pending)
                f.write(bytes(PAGE_BYTES - len(pending)))
            if not lengths:
                raise ValueError("empty dataset")
        np.save(root / "lengths.npy", np.asarray(lengths, dtype=np.int32))
    except BaseException:
        shutil.rmtree(root)
        raise
    return root


def _ids(values, n: int) -> np.ndarray:
    x = np.asarray(values)
    if x.ndim != 1 or x.dtype.kind not in "iu" or not len(x):
        raise ValueError("addresses must be a nonempty 1-D integer array")
    if x.min() < 0 or x.max() >= n:
        raise IndexError("page address out of bounds")
    return np.array(x, dtype=np.int64, copy=True)


def _contiguous(x: np.ndarray) -> bool:
    return len(x) <= 1 or bool(np.all(np.diff(x) == 1))


@dataclass
class _Window:
    ids: np.ndarray
    fetch: np.ndarray
    physical: np.ndarray | None
    miss: np.ndarray | None
    lengths: np.ndarray
    contiguous_fetch: bool
    gpu_ids: torch.Tensor | None = None
    gpu_physical: torch.Tensor | None = None
    gpu_miss: torch.Tensor | None = None
    gpu_lengths: torch.Tensor | None = None


class _NativeGather:
    """Optional CuPy CUDA kernel; page translation happens on the GPU."""
    SOURCE = r"""
extern "C" __global__ void gather_pages(
    const unsigned int* src, unsigned int* dst,
    const long long* ids, const long long* table,
    const long long* miss, long long region_pages,
    long long cache_pages, int virtual_mode) {
    const long long p = blockIdx.x;
    const long long logical = ids[p];
    long long physical = logical;
    if (virtual_mode) {
        const long long base = table[logical / region_pages];
        physical = base >= 0 ? base + logical % region_pages
                             : cache_pages + miss[p];
    }
    // 3072 bytes/page = 768 aligned uint32 values.
    for (int i = threadIdx.x; i < 768; i += blockDim.x)
        dst[p * 768 + i] = src[physical * 768 + i];
}
"""

    def __init__(self, device: torch.device):
        import cupy as cp
        self.cp = cp
        self.device = device
        with cp.cuda.Device(device.index):
            self.kernel = cp.RawKernel(self.SOURCE, "gather_pages")

    def __call__(self, src, ids, table=None, miss=None,
                 region_pages=256, cache_pages=0):
        cp = self.cp
        out = torch.empty((ids.numel(), PAGE_BYTES),
                          dtype=torch.uint8, device=src.device)
        virtual = table is not None
        # Use the exact PyTorch stream, not CuPy's default stream.
        stream = torch.cuda.current_stream(src.device)
        with cp.cuda.Device(self.device.index):
            # ExternalStream remains useful on older CuPy versions.
            if hasattr(cp.cuda.Stream, "from_external") and hasattr(stream, "__cuda_stream__"):
                external = cp.cuda.Stream.from_external(stream)
            else:
                external = cp.cuda.ExternalStream(stream.cuda_stream)
            with external:
                args = [src, out, ids, table if virtual else ids,
                        miss if virtual else ids]
                arrays = [cp.from_dlpack(a) for a in args]
                self.kernel(
                    (ids.numel(),), (256,),
                    (*arrays, np.int64(region_pages),
                     np.int64(cache_pages), np.int32(virtual))
                )
        # External work is enqueued on the same allocator-visible stream.
        for a in args:
            a.record_stream(stream)
        return out


class PreparedPlan:
    """Reusable, fixed-order window plan. Not safe for concurrent iteration.

    Cache selection uses knowledge of the supplied order. Re-plan after
    changing the shuffle. Warm payload bytes exclude initial cache fill;
    metadata transfers are reported separately.
    """
    def __init__(self, owner, mode, windows, cache_ids, table, hits, bank):
        self.owner = owner
        self.mode = mode
        self.windows = windows
        self.cache_ids = cache_ids
        self.table = table
        self.cache_hits = int(hits)
        self.bank = bank
        self.requests = sum(len(w.ids) for w in windows)
        self.source_bytes = sum(int(w.lengths.sum()) for w in windows)
        self.warm_h2d_bytes = (
            sum(len(w.fetch) * PAGE_BYTES for w in windows)
            if owner.device.type == "cuda" and mode != "resident" else 0
        )
        self.cache_bytes = (
            owner.raw.nbytes if mode == "resident" else len(cache_ids) * PAGE_BYTES
        )
        self.cold_h2d_bytes = self.warm_h2d_bytes + self.cache_bytes
        self.metadata_bytes = 0
        self.metadata_preloaded = False
        self.active = False

    def __iter__(self):
        if self.active:
            raise RuntimeError("concurrent iteration of the same plan is not supported")
        self.active = True
        try:
            yield from self.owner._execute(self)
        finally:
            self.active = False

    def batches(self, batch_size: int = 128):
        """Yield RGB [B,32,32,3] and valid byte lengths, including tail."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        for x, lengths in self:
            for a in range(0, len(x), batch_size):
                yield x[a:a+batch_size], lengths[a:a+batch_size]


class PixelMap:
    """Read an existing uncompressed RGB address space.

    auto chooses full GPU residency within resident_mib and available
    VRAM, otherwise a preplanned window with reuse-aware region caching.
    GPU budgets apply to payloads; workspace and metadata are additional.
    """
    def __init__(self, root: str | Path, *, device: str = "auto",
                 resident_mib: float = 512, cache_mib: float = 64,
                 reserve_mib: float = 512, region_pages: int = 256,
                 window_pages: int = 1024, backend: str = "auto",
                 meta_mib: float = 64):
        self.root = Path(root)
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto" else device
        )
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("only CPU and CUDA are supported")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable")
            self.device = torch.device("cuda", self.device.index
                                       if self.device.index is not None
                                       else torch.cuda.current_device())
        if min(resident_mib, cache_mib, reserve_mib, meta_mib) < 0:
            raise ValueError("memory budgets must be nonnegative")
        if region_pages <= 0 or window_pages <= 0:
            raise ValueError("region_pages and window_pages must be positive")
        if backend not in ("auto", "torch", "cuda"):
            raise ValueError("backend must be auto, torch or cuda")
        self.region_pages = int(region_pages)
        self.window_pages = int(window_pages)
        self.resident_budget = int(resident_mib * MIB)
        self.cache_budget = int(cache_mib * MIB)
        self.reserve = int(reserve_mib * MIB)
        self.meta_budget = int(meta_mib * MIB)

        path = self.root / "byte.bin"
        size = path.stat().st_size
        if size == 0 or size % PAGE_BYTES:
            raise ValueError("byte.bin must contain whole nonempty RGB pages")
        self.n = size // PAGE_BYTES
        self.regions = (self.n + self.region_pages - 1) // self.region_pages
        self.raw = np.memmap(path, mode="r", dtype=np.uint8,
                             shape=(self.n, PAGE_BYTES))
        lengths = np.load(self.root / "lengths.npy", allow_pickle=False)
        if (lengths.shape != (self.n,) or lengths.dtype.kind not in "iu"
                or lengths.min() < 0 or lengths.max() > PAGE_BYTES):
            raise ValueError("invalid lengths.npy")
        self.lengths = lengths.astype(np.int32, copy=False)
        self._resident = None
        self.native = None
        self.backend = "torch"
        if backend == "cuda" and self.device.type != "cuda":
            raise ValueError("native backend requires CUDA")
        if self.device.type == "cuda" and backend != "torch":
            try:
                self.native = _NativeGather(self.device)
                self.backend = "cuda"
            except ImportError:
                if backend == "cuda":
                    raise
        self._explicit_native = backend == "cuda"

    def address(self, region: int, page: int, pixel: int = 0,
                channel: int = 0) -> int:
        if not (0 <= region < self.regions and 0 <= page < self.region_pages
                and 0 <= pixel < PAGE_PIXELS and 0 <= channel < 3):
            raise IndexError("invalid region/page/pixel/channel")
        i = region * self.region_pages + page
        if i >= self.n:
            raise IndexError("page past end of dataset")
        return i * PAGE_BYTES + pixel * 3 + channel

    def _available(self) -> int:
        if self.device.type != "cuda":
            return 0
        free, _ = torch.cuda.mem_get_info(self.device)
        return max(0, free - self.reserve - 2*self.window_pages*PAGE_BYTES)

    def _upload(self, dst, ids) -> None:
        if not len(ids):
            return
        # Bounded pinned staging; never materialize the entire dataset in RAM.
        stage = torch.empty((min(len(ids), self.window_pages), PAGE_BYTES),
                            dtype=torch.uint8, pin_memory=True)
        for a in range(0, len(ids), self.window_pages):
            ix = ids[a:a+self.window_pages]
            self._host_gather(stage, ix, _contiguous(ix))
            dst[a:a+len(ix)].copy_(stage[:len(ix)], non_blocking=True)
            torch.cuda.current_stream(self.device).synchronize()

    def _host_gather(self, stage, ids, seq):
        if not len(ids):
            return
        target = stage[:len(ids)].numpy()
        if seq:
            np.copyto(target, self.raw[ids[0]:ids[0]+len(ids)])
        else:
            np.take(self.raw, ids, axis=0, out=target, mode="clip")

    def _load_resident(self):
        if self._resident is not None:
            return
        self._resident = torch.empty((self.n, PAGE_BYTES), dtype=torch.uint8,
                                     device=self.device)
        self._upload(self._resident, np.arange(self.n, dtype=np.int64))

    def prepare(self, order, *, mode="auto", preload_metadata=True) -> PreparedPlan:
        """Compile an address sequence into reusable windows.

        Modes: auto, resident (full GPU), window (region cache + dedup),
        dedup (no region cache), pinned (direct transfer), cpu.
        """
        ids = _ids(order, self.n)
        if mode not in ("auto", "resident", "window", "dedup", "pinned", "cpu"):
            raise ValueError("invalid mode")
        if self.device.type == "cpu":
            if mode not in ("auto", "cpu"):
                raise ValueError("GPU modes require CUDA")
            mode = "cpu"
        elif mode == "cpu":
            raise ValueError("construct PixelMap(device='cpu') for CPU mode")
        available = self._available()
        if mode == "auto":
            mode = ("resident" if self._resident is not None or
                    self.raw.nbytes <= min(self.resident_budget, available)
                    else "window")
        if mode == "resident":
            if self._resident is None and self.raw.nbytes > available:
                raise MemoryError("dataset exceeds available VRAM budget")
            self._load_resident()

        chunks = [ids[a:a+self.window_pages]
                  for a in range(0, len(ids), self.window_pages)]
        table = np.full(self.regions, -1, dtype=np.int64)
        cache_parts = []
        cursor = 0
        rp = self.region_pages
        if mode == "window" and self.cache_budget:
            scores = np.zeros(self.regions, dtype=np.int64)
            for chunk in chunks:
                np.add.at(scores, np.unique(chunk)//rp, 1)
            sizes = np.minimum(rp, self.n - np.arange(self.regions)*rp)
            scores -= sizes
            cap = min(self.cache_budget, available)//PAGE_BYTES
            for r in np.argsort(-scores):
                if scores[r] <= 0:
                    break
                size = int(sizes[r])
                if cursor + size > cap:
                    continue
                table[r] = cursor
                cursor += size
                cache_parts.append(np.arange(r*rp, r*rp+size, dtype=np.int64))
        cache_ids = (np.concatenate(cache_parts) if cache_parts else
                     np.empty(0, dtype=np.int64))
        windows = []
        hits = 0
        needs_bank = False
        for chunk in chunks:
            physical = miss = None
            fetch = chunk
            if mode in ("window", "dedup"):
                base = table[chunk//rp]
                absent = base < 0
                h = int((~absent).sum())
                hits += h
                unique, inverse = np.unique(chunk[absent], return_inverse=True)
                if h or len(unique) != len(chunk):
                    fetch = unique
                    physical = base + chunk % rp
                    physical[absent] = cursor + inverse
                    miss = np.full(len(chunk), -1, dtype=np.int64)
                    miss[absent] = inverse
                    needs_bank = True
            elif mode == "resident":
                fetch = np.empty(0, dtype=np.int64)
                hits += len(chunk)
            windows.append(_Window(chunk, fetch, physical, miss,
                                   self.lengths[chunk], _contiguous(fetch)))

        bank = table_gpu = None
        if needs_bank:
            bank = torch.empty((cursor + max(len(w.fetch) for w in windows
                                             if w.physical is not None), PAGE_BYTES),
                               dtype=torch.uint8, device=self.device)
            self._upload(bank[:cursor], cache_ids)
            if self.native is not None:
                table_gpu = torch.from_numpy(table).to(self.device)
        plan = PreparedPlan(self, mode, windows, cache_ids, table_gpu, hits, bank)
        arrays = []
        if self.device.type == "cuda":
            for w in windows:
                arrays.append((w, "gpu_lengths", w.lengths))
                if mode == "resident" or (w.physical is not None and self.native is not None):
                    arrays.append((w, "gpu_ids", w.ids))
                if w.physical is not None:
                    # Always retain physical indices for the torch fallback.
                    arrays.append((w, "gpu_physical", w.physical))
                    if self.native is not None:
                        arrays.append((w, "gpu_miss", w.miss))
            plan.metadata_bytes = sum(a.nbytes for _, _, a in arrays)
            if (preload_metadata and plan.metadata_bytes
                    <= min(self.meta_budget, self._available())):
                for w, key, arr in arrays:
                    setattr(w, key, torch.from_numpy(arr).to(self.device))
                plan.metadata_preloaded = True
            torch.cuda.current_stream(self.device).synchronize()
        return plan

    def _meta(self, w, key, arr):
        x = getattr(w, key)
        return x if x is not None else torch.from_numpy(arr).to(self.device)

    def _gather(self, src, physical, *, ids=None, table=None, miss=None,
                cache_pages=0):
        if self.native is not None:
            try:
                return self.native(src, physical if ids is None else ids,
                                   table, miss, self.region_pages, cache_pages)
            except Exception:
                if self._explicit_native:
                    raise
                # Auto may fall back when CuPy/NVRTC is incompatible.
                self.native = None
                self.backend = "torch"
        return torch.index_select(src, 0, physical)

    def _execute(self, plan) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if self.device.type == "cpu":
            for w in plan.windows:
                x = torch.from_numpy(self.raw[w.ids])
                yield x.view(-1,32,32,3), torch.from_numpy(w.lengths.copy())
            return

        stream = torch.cuda.current_stream(self.device)
        stages = []
        if any(len(w.fetch) for w in plan.windows):
            for _ in range(2):
                stages.append((torch.empty((self.window_pages, PAGE_BYTES),
                                           dtype=torch.uint8, pin_memory=True),
                               torch.cuda.Event(), False))
        try:
            for i, w in enumerate(plan.windows):
                if torch.cuda.current_stream(self.device) != stream:
                    raise RuntimeError("do not change CUDA stream during plan iteration")
                lens = self._meta(w, "gpu_lengths", w.lengths)
                if plan.mode == "resident":
                    ix = self._meta(w, "gpu_ids", w.ids)
                    x = self._gather(self._resident, ix)
                else:
                    q = len(w.fetch)
                    if q:
                        slot = i % 2
                        stage, event, busy = stages[slot]
                        if busy:
                            event.synchronize()
                        self._host_gather(stage, w.fetch, w.contiguous_fetch)
                        if w.physical is None:
                            x = torch.empty((len(w.ids), PAGE_BYTES),
                                            dtype=torch.uint8, device=self.device)
                            x.copy_(stage[:q], non_blocking=True)
                        else:
                            a = len(plan.cache_ids)
                            plan.bank[a:a+q].copy_(stage[:q], non_blocking=True)
                        event.record(stream)
                        stages[slot] = (stage, event, True)
                    if w.physical is not None:
                        physical = self._meta(w, "gpu_physical", w.physical)
                        if self.native is not None:
                            ix = self._meta(w, "gpu_ids", w.ids)
                            miss = self._meta(w, "gpu_miss", w.miss)
                            x = self._gather(plan.bank, physical, ids=ix,
                                             table=plan.table, miss=miss,
                                             cache_pages=len(plan.cache_ids))
                        else:
                            x = self._gather(plan.bank, physical)
                yield x.view(-1,32,32,3), lens
        finally:
            # The iterator owns its pinned buffers. Wait only before releasing
            # them; same-stream ordering protects the shared scratch bank.
            for _, event, busy in stages:
                if busy:
                    event.synchronize()

    def read(self, addresses):
        """Return independent tensors for up to one window."""
        ids = _ids(addresses, self.n)
        if len(ids) > self.window_pages:
            raise ValueError("read exceeds window_pages; use prepare()")
        mode = "resident" if self._resident is not None else (
            "cpu" if self.device.type == "cpu" else "pinned")
        plan = self.prepare(ids, mode=mode)
        return next(iter(plan))
