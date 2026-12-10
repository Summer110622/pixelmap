"""Portable, immutable PXMAP v1.0 storage; see docs/PXMAP-v1.md."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import operator
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Iterable, Iterator

import numpy as np

MAGIC = b"PIXMAP\r\n"
VERSION = (1, 0)
HEADER_BYTES = 4096
PAGE_PIXELS = 1024
CHANNELS = 3
PAGE_BYTES = PAGE_PIXELS * CHANNELS
DEFAULT_REGION_PAGES = 256
ALIGN = 4096
BLOCK = 4 * 1024 * 1024
PREFIX = struct.Struct("<8sHHIIIIIQQQQQ32s32s")
assert PREFIX.size == 136


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


@dataclass(frozen=True)
class FormatInfo:
    major: int
    minor: int
    page_count: int
    valid_bytes: int
    region_pages: int
    data_offset: int
    lengths_offset: int
    file_bytes: int
    data_sha256: str
    lengths_sha256: str

    @property
    def payload_bytes(self) -> int:
        return self.page_count * PAGE_BYTES

    @property
    def overhead_bytes(self) -> int:
        return self.file_bytes - self.payload_bytes

    def address(self, region: int, page: int, pixel: int = 0, channel: int = 0) -> int:
        if not (0 <= region and 0 <= page < self.region_pages
                and 0 <= pixel < PAGE_PIXELS and 0 <= channel < CHANNELS):
            raise IndexError("invalid region/page/pixel/channel")
        idx = region * self.region_pages + page
        if idx >= self.page_count:
            raise IndexError("page outside address space")
        return self.data_offset + idx * PAGE_BYTES + pixel * CHANNELS + channel


@dataclass(frozen=True)
class MappedPixelMap:
    info: FormatInfo
    pages: np.memmap
    lengths: np.memmap


def _header(path: Path) -> FormatInfo:
    with path.open("rb") as f:
        header = f.read(HEADER_BYTES)
        actual_size = os.fstat(f.fileno()).st_size
    if len(header) != HEADER_BYTES:
        raise ValueError("truncated PXMAP header")
    prefix = header[:PREFIX.size]
    if hashlib.sha256(prefix).digest() != header[PREFIX.size:PREFIX.size+32]:
        raise ValueError("PXMAP header checksum mismatch")
    if any(header[PREFIX.size+32:]):
        raise ValueError("nonzero reserved header bytes")
    (magic, major, minor, hs, flags, pixels, channels, region, count,
     valid, data, lens, size, dh, lh) = PREFIX.unpack(prefix)
    if magic != MAGIC or (major, minor) != VERSION:
        raise ValueError("unsupported PXMAP magic or version")
    if (hs, flags, pixels, channels, data) != (HEADER_BYTES, 0, PAGE_PIXELS, CHANNELS, HEADER_BYTES):
        raise ValueError("unsupported PXMAP layout")
    if not count or not region or valid > count*PAGE_BYTES:
        raise ValueError("invalid PXMAP counts")
    if lens != _align(data + count*PAGE_BYTES) or size != lens+count*2 or size != actual_size:
        raise ValueError("invalid PXMAP offsets or file size")
    return FormatInfo(major, minor, count, valid, region, data, lens, size,
                      dh.hex(), lh.hex())


def _validate_lengths(lengths, n: int) -> int:
    if lengths.shape != (n,) or lengths.dtype.kind not in "iu":
        raise ValueError("invalid page length table")
    total = 0
    for a in range(0, n, 1 << 20):
        x = lengths[a:a+(1 << 20)]
        if x.min() < 0 or x.max() > PAGE_BYTES:
            raise ValueError("page length exceeds page capacity")
        total += int(x.sum(dtype=np.uint64))
    return total


def open_pxmap(path: str | Path) -> MappedPixelMap:
    """Map read-only, checking header, bounds and length values.

    Use verify_pxmap to check every payload byte.
    """
    path = Path(path)
    info = _header(path)
    pages = np.memmap(path, dtype=np.uint8, mode="r",
                      offset=info.data_offset, shape=(info.page_count, PAGE_BYTES))
    lengths = np.memmap(path, dtype="<u2", mode="r",
                        offset=info.lengths_offset, shape=(info.page_count,))
    if _validate_lengths(lengths, info.page_count) != info.valid_bytes:
        raise ValueError("PXMAP valid-byte total mismatch")
    return MappedPixelMap(info, pages, lengths)


def open_legacy(root: str | Path):
    root = Path(root)
    path = root / "byte.bin"
    size = path.stat().st_size
    if not size or size % PAGE_BYTES:
        raise ValueError("legacy byte.bin must contain complete pages")
    n = size // PAGE_BYTES
    pages = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, PAGE_BYTES))
    lengths = np.load(root / "lengths.npy", allow_pickle=False, mmap_mode="r")
    _validate_lengths(lengths, n)
    return pages, lengths


def _digest(f, offset: int, n: int) -> str:
    f.seek(offset)
    h = hashlib.sha256()
    while n:
        x = f.read(min(n, BLOCK))
        if not x:
            raise ValueError("unexpected EOF")
        h.update(x)
        n -= len(x)
    return h.hexdigest()


def verify_pxmap(path: str | Path) -> FormatInfo:
    """Check all payload, metadata, header and alignment bytes."""
    mapped = open_pxmap(path)
    info = mapped.info
    with Path(path).open("rb") as f:
        if _digest(f, info.data_offset, info.payload_bytes) != info.data_sha256:
            raise ValueError("PXMAP payload SHA-256 mismatch")
        gap = info.lengths_offset - info.data_offset - info.payload_bytes
        if any(f.read(gap)):
            raise ValueError("PXMAP alignment padding is not zero")
        if _digest(f, info.lengths_offset, info.page_count*2) != info.lengths_sha256:
            raise ValueError("PXMAP length table SHA-256 mismatch")
    return info


def _write_pages(path: str | Path, pages: Iterable[tuple[bytes, int]],
                 *, region_pages: int, overwrite: bool) -> Path:
    path = Path(path)
    region_pages = operator.index(region_pages)
    if not 0 < region_pages <= 0xffffffff:
        raise ValueError("region_pages must fit nonzero uint32")
    if not overwrite and path.exists():
        raise FileExistsError(path)

    data_hash, length_hash = hashlib.sha256(), hashlib.sha256()
    count = valid = 0
    payload_buf, length_buf = bytearray(), bytearray()
    temp = None
    try:
        with tempfile.TemporaryFile(dir=path.parent) as lens_file:
            with tempfile.NamedTemporaryFile(
                mode="w+b", prefix="."+path.name+".", suffix=".pxmap.tmp",
                dir=path.parent, delete=False
            ) as f:
                temp = Path(f.name)
                f.write(bytes(HEADER_BYTES))

                def flush():
                    if payload_buf:
                        f.write(payload_buf)
                        lens_file.write(length_buf)
                        data_hash.update(payload_buf)
                        length_hash.update(length_buf)
                        payload_buf.clear()
                        length_buf.clear()

                for row, n in pages:
                    row = memoryview(row).cast("B")
                    n = operator.index(n)
                    if len(row) != PAGE_BYTES or not 0 <= n <= PAGE_BYTES:
                        raise ValueError("invalid page or valid length")
                    payload_buf.extend(row)
                    length_buf.extend(struct.pack("<H", n))
                    count += 1
                    valid += n
                    if len(payload_buf) >= BLOCK:
                        flush()
                flush()
                if not count:
                    raise ValueError("empty dataset")
                data_end = HEADER_BYTES + count*PAGE_BYTES
                lengths_offset = _align(data_end)
                size = lengths_offset + count*2
                if size >= 1 << 64:
                    raise OverflowError("PXMAP exceeds uint64 file size")
                f.write(bytes(lengths_offset-data_end))
                lens_file.seek(0)
                shutil.copyfileobj(lens_file, f, BLOCK)
                assert f.tell() == size
                prefix = PREFIX.pack(
                    MAGIC, *VERSION, HEADER_BYTES, 0, PAGE_PIXELS, CHANNELS,
                    region_pages, count, valid, HEADER_BYTES, lengths_offset,
                    size, data_hash.digest(), length_hash.digest()
                )
                f.seek(0)
                f.write(prefix)
                f.write(hashlib.sha256(prefix).digest())
                f.flush()
                os.fsync(f.fileno())

        # Publish a complete file on the same filesystem.
        if overwrite:
            os.replace(temp, path)
        else:
            os.link(temp, path)  # atomic no-clobber on supported filesystems
        return path
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _byte_pages(chunks: Iterable[bytes]) -> Iterator[tuple[bytes, int]]:
    pending = bytearray()
    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise TypeError("chunks must be bytes")
        if pending:
            n = min(PAGE_BYTES-len(pending), len(chunk))
            pending.extend(chunk[:n])
            chunk = chunk[n:]
            if len(pending) == PAGE_BYTES:
                yield bytes(pending), PAGE_BYTES
                pending.clear()
        end = len(chunk)//PAGE_BYTES*PAGE_BYTES
        for a in range(0, end, PAGE_BYTES):
            yield chunk[a:a+PAGE_BYTES], PAGE_BYTES
        pending.extend(chunk[end:])
    if pending:
        yield bytes(pending).ljust(PAGE_BYTES, b"\0"), len(pending)


def write_pxmap(path: str | Path, documents: Iterable[str | bytes],
                *, separator: bytes = b"\n\n",
                region_pages: int = DEFAULT_REGION_PAGES,
                overwrite: bool = False) -> Path:
    """Store an iterable of UTF-8 text or binary documents without compression."""
    if not isinstance(separator, bytes):
        raise TypeError("separator must be bytes")

    def chunks():
        for i, doc in enumerate(documents):
            if i:
                yield separator
            if isinstance(doc, str):
                yield doc.encode("utf-8")
            elif isinstance(doc, bytes):
                yield doc
            else:
                raise TypeError("documents must be str or bytes")

    return _write_pages(path, _byte_pages(chunks()), region_pages=region_pages,
                        overwrite=overwrite)


def pack_files(path: str | Path, inputs: Iterable[str | Path], *,
               region_pages: int = DEFAULT_REGION_PAGES,
               overwrite: bool = False) -> Path:
    """Concatenate input files exactly, using bounded reads."""
    paths = [Path(p) for p in inputs]
    if any(p.resolve() == Path(path).resolve() for p in paths):
        raise ValueError("output must not replace an input")

    def chunks():
        for p in paths:
            with p.open("rb") as f:
                while True:
                    x = f.read(BLOCK)
                    if not x:
                        break
                    yield x

    return _write_pages(path, _byte_pages(chunks()), region_pages=region_pages,
                        overwrite=overwrite)


def convert_legacy(root: str | Path, path: str | Path, *,
                   region_pages: int = DEFAULT_REGION_PAGES,
                   overwrite: bool = False) -> Path:
    """Preserve every legacy page byte, including unused padding."""
    root = Path(root)
    if Path(path).resolve() in {(root/"byte.bin").resolve(), (root/"lengths.npy").resolve()}:
        raise ValueError("output must not replace a legacy input")
    pages, lengths = open_legacy(root)
    return _write_pages(path, zip(pages, lengths), region_pages=region_pages,
                        overwrite=overwrite)


def unpack_pxmap(path: str | Path, output: str | Path, *,
                 verify: bool = True) -> Path:
    """Recover the ordered valid byte stream, excluding page padding."""
    if verify:
        verify_pxmap(path)
    mapped = open_pxmap(path)
    output = Path(output)
    f = output.open("xb")
    try:
        with f:
            for row, n in zip(mapped.pages, mapped.lengths):
                f.write(memoryview(row)[:int(n)])
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return output
