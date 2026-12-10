import hashlib
import struct
import numpy as np
import pytest
import torch

from pixelmap import (PixelMap, PAGE_BYTES, write_pxmap, open_pxmap,
                      verify_pxmap, convert_legacy, pack_files, unpack_pxmap)


def test_exact_layout(tmp_path):
    path = write_pxmap(tmp_path/"one.pxmap", [b"abc"], region_pages=17)
    h = path.read_bytes()
    assert h[:8] == b"PIXMAP\r\n"
    assert struct.unpack_from("<HH", h, 8) == (1, 0)
    assert struct.unpack_from("<IIIII", h, 12) == (4096, 0, 1024, 3, 17)
    assert struct.unpack_from("<QQQQQ", h, 32) == (1, 3, 4096, 8192, 8194)
    assert h[4096:4099] == b"abc"
    assert h[4099:8192] == bytes(4093)
    assert h[8192:] == b"\x03\x00"
    assert h[72:104] == hashlib.sha256(h[4096:7168]).digest()
    assert h[104:136] == hashlib.sha256(h[8192:]).digest()
    assert h[136:168] == hashlib.sha256(h[:136]).digest()
    info = verify_pxmap(path)
    assert info.address(0, 0, 7, 2) == 4096+23
    assert info.overhead_bytes == 8194-3072
    with pytest.raises(IndexError):
        info.address(0, 1)
    with pytest.raises(FileExistsError):
        write_pxmap(path, [b"replace"])
    assert path.read_bytes() == h


def test_stream_utf8_and_loader(tmp_path):
    docs = ["a"*3071+"日本", "PixelMap", ""]
    path = write_pxmap(tmp_path/"text.pxmap", iter(docs), region_pages=1)
    m = open_pxmap(path)
    assert m.pages.dtype == np.uint8
    assert m.lengths.dtype == np.dtype("<u2")
    assert not m.pages.flags.writeable
    assert unpack_pxmap(path, tmp_path/"text.txt").read_bytes() == "\n\n".join(docs).encode("utf8")
    pm = PixelMap(path, device="cpu", window_pages=2)
    assert pm.region_pages == 1
    ids = np.array([1, 0, 1])
    batches = list(pm.prepare(ids).batches(1))
    np.testing.assert_array_equal(torch.cat([x.flatten(1) for x,_ in batches]).numpy(), m.pages[ids])
    assert torch.cat([v for _,v in batches]).dtype == torch.int32
    np.testing.assert_array_equal(torch.cat([v for _,v in batches]).numpy(), m.lengths[ids])
    assert pm.address(1, 0) == PAGE_BYTES
    assert pm.info.address(1, 0) == 4096 + PAGE_BYTES


@pytest.mark.parametrize("where", ["header", "payload", "padding", "lengths", "truncated", "extra"])
def test_corruption(tmp_path, where):
    path = write_pxmap(tmp_path/"bad.pxmap", [b"abc"])
    data = bytearray(path.read_bytes())
    offsets = {"header": 28, "payload": 4096, "padding": 7168, "lengths": 8192}
    if where == "truncated":
        del data[-1:]
    elif where == "extra":
        data += b"\0"
    else:
        data[offsets[where]] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError):
        verify_pxmap(path)


def test_legacy_conversion(tmp_path):
    root = tmp_path/"legacy"
    root.mkdir()
    pages = np.arange(3*PAGE_BYTES, dtype=np.int64).astype(np.uint8).reshape(3, PAGE_BYTES)
    lens = np.array([3072, 0, 33], dtype=np.int32)
    pages.tofile(root/"byte.bin")
    np.save(root/"lengths.npy", lens)
    dest = convert_legacy(root, tmp_path/"legacy.pxmap", region_pages=2)
    m = open_pxmap(dest)
    np.testing.assert_array_equal(m.pages, pages)
    np.testing.assert_array_equal(m.lengths, lens)
    assert verify_pxmap(dest).valid_bytes == 3105
    assert unpack_pxmap(dest, tmp_path/"bytes").read_bytes() == pages[0].tobytes()+pages[2,:33].tobytes()
    assert PixelMap(root, device="cpu").n == PixelMap(dest, device="cpu").n


def test_pack_and_atomic_failure(tmp_path):
    first, second = tmp_path/"a", tmp_path/"b"
    first.write_bytes(b"a"*3071)
    second.write_bytes(b"\x00\xff")
    path = pack_files(tmp_path/"joined.pxmap", [first, second])
    verify_pxmap(path)
    assert unpack_pxmap(path, tmp_path/"out").read_bytes() == first.read_bytes()+second.read_bytes()
    original = path.read_bytes()
    def broken():
        yield b"a"*5000
        raise RuntimeError("source failed")
    with pytest.raises(RuntimeError):
        write_pxmap(path, broken(), overwrite=True)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.pxmap.tmp"))
    with pytest.raises(ValueError):
        write_pxmap(tmp_path/"empty.pxmap", [])
    assert not (tmp_path/"empty.pxmap").exists()
    write_pxmap(path, [b"replacement"], overwrite=True)
    assert verify_pxmap(path).valid_bytes == 11


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["resident", "window", "pinned", "dedup"])
def test_cuda_pxmap(tmp_path, mode):
    path = write_pxmap(tmp_path/"gpu.pxmap", [bytes(range(256))*100])
    pm = PixelMap(path, device="cuda", backend="torch", window_pages=4,
                  region_pages=2, reserve_mib=0, cache_mib=0.02)
    ids = np.array([0,1,0,8,0,1,1,0,8])
    out = list(pm.prepare(ids, mode=mode))
    np.testing.assert_array_equal(torch.cat([x.flatten(1) for x,_ in out]).cpu().numpy(), pm.raw[ids])
