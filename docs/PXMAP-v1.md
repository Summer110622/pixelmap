# PXMAP dataset storage format v1.0

Status: project format specification, not a standards-body standard.
Extension: .pxmap. All integers unsigned little-endian; offsets absolute.
No compression, tokenizer, external indexes or pickle. Immutable while mapped.

## Header

Exactly 4096 bytes, no implicit struct padding.

| Offset | Size | Type | Meaning |
|---:|---:|---|---|
| 0 | 8 | bytes | ASCII PIXMAP followed by CR LF (50 49 58 4d 41 50 0d 0a hex) |
| 8 | 2 | u16 | Major = 1 |
| 10 | 2 | u16 | Minor = 0 |
| 12 | 4 | u32 | Header size = 4096 |
| 16 | 4 | u32 | Flags = 0 |
| 20 | 4 | u32 | Pixels per page = 1024 |
| 24 | 4 | u32 | Channels = 3 |
| 28 | 4 | u32 | Default region pages R > 0 (recommended 256) |
| 32 | 8 | u64 | Page count N > 0 |
| 40 | 8 | u64 | Sum of valid byte lengths |
| 48 | 8 | u64 | Data offset = 4096 |
| 56 | 8 | u64 | Length table offset L |
| 64 | 8 | u64 | Exact file size F |
| 72 | 32 | bytes | SHA-256 of all N*3072 payload bytes |
| 104 | 32 | bytes | SHA-256 of all 2*N length table bytes |
| 136 | 32 | bytes | SHA-256 of header bytes [0,136) |
| 168 | 3928 | bytes | Reserved: all zero |

Reject unsupported versions, flags, dimensions, nonzero reserved bytes,
invalid header digest, impossible counts or offsets, truncated files
and extra trailing bytes.

## Address space

Each page is 3072 bytes (32 x 32 x 3 RGB uint8, row major). R,G,B are
consecutive bytes; no color-space semantics are implied.

For zero-based page i, pixel x in [0,1024), channel c in [0,3):

    file_offset = 4096 + 3072*i + 3*x + c

With region size R, region r and page p in [0,R), i = R*r + p.
Regions add no storage padding. The final region may be incomplete.
A loader may override the region size without changing the file.

Let E = 4096 + 3072*N. Payload occupies [4096,E).
L = ceil(E/4096)*4096. Bytes [E,L) are zero.
Lengths occupy [L,L+2*N); F = L+2*N. No footer.
Every length n_i is uint16 in [0,3072]. Sum(n_i) equals the header count.
Concatenate page_i[:n_i] in order to reconstruct the valid byte stream.
All page bytes, including unused padding, are hashed. New stream writers
zero-fill final padding; legacy converters preserve all page bytes.
The canonical stream writer rejects an empty stream.

## Independent reader

After validating the header as above:

```python
import struct
import numpy as np
with open("dataset.pxmap", "rb") as f:
    h = f.read(4096)
n = struct.unpack_from("<Q", h, 32)[0]
l = struct.unpack_from("<Q", h, 56)[0]
pixels = np.memmap("dataset.pxmap", mode="r", dtype="u1",
                   offset=4096, shape=(n, 32, 32, 3))
lengths = np.memmap("dataset.pxmap", mode="r", dtype="<u2",
                    offset=l, shape=(n,))
```

The example illustrates the layout, not full validation.

## Capacity

    F = align4096(4096 + 3072*N) + 2*N

Length table overhead = 2/3072 = 0.065104% of padded payload.
Header and alignment add 4096 to 8191 bytes, and stream final-page
padding up to 3071 bytes. For 8192 pages the payload is 24 MiB;
total file size is 25186304 bytes (24.01953125 MiB).

## Conformance

- Open validates header integrity, bounds, length values and valid-byte
  total. Full verification also hashes payload/table and checks alignment
  padding. Hashes detect corruption; they are not authentication.
- Stream writers stage output on the same filesystem, flush and fsync
  it, then publish atomically. Reference no-clobber publication uses
  hard links; unsupported filesystems may reject this. Explicit overwrite
  uses atomic replace. Directory fsync is not guaranteed.
- UTF-8 characters may cross pages; decode the reconstructed byte stream.
  Document boundaries, modality labels, a global multi-shard manifest
  and hardware virtual memory are outside v1. Independent shards may
  be used. No cache or device address is persisted.
- CPU, pinned memory and GPU loaders consume the same immutable data.
  Runtime request deduplication does not compress the stored dataset.
