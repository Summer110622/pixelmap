# PixelMap

Uncompressed, lossless RGB page-addressable datasets for PyTorch. PixelMap treats raw bytes as a logical pixel address space rather than separate encoded images. It is not a replacement for hardware virtual memory or a claim that RGB bytes are inherently faster than other equivalent byte layouts.

## Installation

```bash
pip install .
# Optional native CUDA kernel (choose a CuPy distribution matching your CUDA):
pip install ".[cuda12]"
```

CPU and PyTorch CUDA work without CuPy. The optional CuPy kernel performs logical-region address translation and a coalesced page gather on the caller's PyTorch CUDA stream. Auto backend falls back to PyTorch if CuPy cannot be used; request backend="cuda" to require it.

## Quick start

```python
from pixelmap import PixelMap, write_pxmap, verify_pxmap
import numpy as np

write_pxmap("corpus.pxmap", ["Hello, PixelMap!", "日本語もバイト単位で保持します。"])
verify_pxmap("corpus.pxmap")
pm = PixelMap("corpus.pxmap", device="auto", resident_mib=512, cache_mib=64)
plan = pm.prepare(np.random.default_rng(42).permutation(pm.n))
print(plan.mode, pm.backend)
for pixels, lengths in plan.batches(128):
    # pixels: [B, 32, 32, 3], uint8; lengths: valid UTF-8/byte payload
    x = pixels.permute(0, 3, 1, 2).float() / 255
    # model(x)
```

**PXMAP v1.0** is the canonical single-file dataset format. See [the binary specification](docs/PXMAP-v1.md). The file contains a versioned 4096-byte header, contiguous RGB pages, and a little-endian uint16 valid-length table. All three sections have integrity checks. Fixed-size page addressing requires no variable-length offset table. NumPy can map the format directly; GPU placement is independent of storage.

### Storage CLI

```bash
pixelmap pack corpus.pxmap input.txt
pixelmap convert-legacy /content/pixel_bench_zb9_dmgc fineweb.pxmap
pixelmap inspect fineweb.pxmap
pixelmap verify fineweb.pxmap
pixelmap unpack fineweb.pxmap recovered.txt
python -m pixelmap.benchmark fineweb.pxmap --cache-mib 6
```

Streaming Hugging Face datasets:

```python
from datasets import load_dataset
from pixelmap import write_pxmap

ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT",
                  split="train", streaming=True)
write_pxmap("fineweb.pxmap", (row["text"] for row in ds.take(10000)))
```

Text documents are UTF-8 encoded and separated by two newline bytes by default. Use separator=b"" for exact concatenation. File packing concatenates files verbatim. Document boundaries are not indexed. Large datasets can use independent .pxmap shards; v1 does not define a global shard manifest or modality metadata. The header's region size is a loader hint, not physical padding.

Existing Colab experiments can still be opened directly using their directory containing byte.bin and lengths.npy. No tokenizer, PNG conversion, BPE, or other compression is required. Original bytes can be recovered by concatenating each page's valid prefix in original order; do not decode split UTF-8 pages independently.

## Architecture

- Page = 1024 RGB pixels = 3072 bytes. Default region = 256 pages = 768 KiB.
- Logical byte address = ((region * region_pages + page) * 1024 + pixel) * 3 + channel.
- Full residency when the dataset fits the configured and available VRAM budget; otherwise fixed-order windows with a bounded region cache and pinned staging.
- Select cache regions only when the sum of unique requests across windows exceeds the region's page count. Deduplicate missing page requests within each window, not the underlying data.
- CUDA address translation / gather is optional; a PyTorch implementation is the reference fallback.
- Outputs own their storage (batch slices share the window output). Do not mutate the prepared metadata. A plan is reusable for the same address order but not concurrently iterable. Prepare a fresh plan after reshuffling.
- No online eviction, physical disk bypass, CUDA VMM, automatic training prefetch or GPU/compute overlap is claimed. CPU page cache remains in use. Region cache, scratch bank, output tensors, and metadata are separate VRAM allocations.

Modes: auto, resident, window (cache + deduplication), dedup (deduplication only), pinned (direct window transfer), and cpu. Explicit resident checks available VRAM but overrides the automatic resident budget. Cache budget applies to cached payload, not the scratch/output workspace; keep reserve_mib large enough for the model. Optional GPU metadata preload is bounded by meta_mib.

## Experimental v4 results (reference)

User-reported Tesla T4 / FineWeb experiment, 8192 pages (24 MiB), window 1024, maximum region cache 6 MiB. Values are original-text MiB/s, **warm** (setup and initial cache upload excluded).

| Workload | RAW Pinned Window | RAW Dedup Window | PixelMap v4 | RAW GPU Torch | RAW GPU CUDA |
|---|---:|---:|---:|---:|---:|
| Sequential | 6556.85 | 6412.46 | 6352.83 | 54697.33 | 60249.10 |
| Global Random | 5435.33 | 5637.48 | 5540.12 | 57753.78 | 55203.09 |
| Region Random | 5452.42 | 5339.59 | 5563.97 | 54720.65 | 59662.88 |
| Hot/Cold 90/10 | 6219.82 | 7745.54 | 17987.67 | 63081.92 | 64225.10 |

Hot/Cold v4 used 3 MiB of cached payload, 90.77% cache hits, and 2.2031 MiB warm payload H2D (90.82% lower than 24 MiB; 5.2031 MiB including cache fill). Warm speedup was 2.89x over pinned windows, but cold v4 throughput was 4119.16 MiB/s versus pinned 4565.89 MiB/s. Full GPU residency was fastest for all warm workloads; the best observed result was 64225.10 MiB/s (62.72 GiB/s). The reference experiment reported 196608 integrity-checked requests.

These measurements are from a Colab prototype, not independently reproduced by this refactored package. This small dataset is OS-cache-resident, and GPU resident bandwidth excludes PCIe payload transfers after initial upload. The numbers measure loader throughput, not model training speed, SSD bandwidth, or an intrinsic advantage of RGB representation.

## Reproduce

```bash
python -m pixelmap.benchmark /content/pixel_bench_zb9_dmgc --cache-mib 6 --backend auto
python -m pixelmap.benchmark /content/pixel_bench_zb9_dmgc --backend torch
python -m pytest -q
```

The benchmark compares equal window sizes, audits each output against the input, randomizes timing order, reports median/min/max, separates preparation from warm passes, and exports CSV. H2D counters measure data payload rather than metadata or actual PCIe hardware counters. Full-resident cold setup includes initial upload. CPU tests can run without CUDA; GPU tests require a CUDA runner. This implementation is a reconstruction of the reported v4 design, not a verbatim port of the Colab kernel.
