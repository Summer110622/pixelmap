from pathlib import Path

import numpy as np
import pytest
import torch

from pixelmap import PixelMap, PAGE_BYTES, write_pixelmap


@pytest.fixture
def dataset(tmp_path: Path):
    rng = np.random.default_rng(91)
    data = rng.integers(0, 256, PAGE_BYTES*9+17, dtype=np.uint8).tobytes()
    root = write_pixelmap(tmp_path/"map", [data[:123], data[123:]], separator=b"")
    return root, data


def test_storage_roundtrip(dataset):
    root, data = dataset
    pm = PixelMap(root, device="cpu", region_pages=4, window_pages=3)
    recovered = b"".join(row[:n].tobytes() for row, n in zip(pm.raw, pm.lengths))
    assert recovered == data
    assert pm.address(1, 0, 7, 2) == 4*PAGE_BYTES+23
    assert pm.address(2, 1, 0, 0) == 9*PAGE_BYTES
    with pytest.raises(IndexError):
        pm.address(2, 2)


def test_cpu_order_duplicates_tail(dataset):
    root, _ = dataset
    pm = PixelMap(root, device="cpu", window_pages=3)
    ids = np.array([9, 2, 2, 0, 5, 1, 8])
    plan = pm.prepare(ids)
    assert plan.mode == "cpu"
    out = list(plan.batches(2))
    np.testing.assert_array_equal(torch.cat([x.flatten(1) for x,_ in out]).numpy(),
                                  pm.raw[ids])
    np.testing.assert_array_equal(torch.cat([n for _,n in out]).numpy(), pm.lengths[ids])
    assert sum(len(x) for x,_ in out) == len(ids)
    with pytest.raises(IndexError):
        pm.read([-1])
    with pytest.raises(ValueError):
        pm.read([1.5])
    with pytest.raises(ValueError):
        pm.read([0, 1, 2, 3])


def test_utf8_and_separator(tmp_path):
    docs = ["あ"*1025, "PixelMap", ""]
    path = write_pixelmap(tmp_path/"text", docs)
    pm = PixelMap(path, device="cpu")
    result = b"".join(row[:n].tobytes() for row, n in zip(pm.raw, pm.lengths))
    assert result.decode("utf8") == "\n\n".join(docs)
    with pytest.raises(FileExistsError):
        write_pixelmap(path, ["never overwrite"])
    with pytest.raises(ValueError):
        write_pixelmap(tmp_path/"empty", [])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("backend", ["torch", "cuda"])
@pytest.mark.parametrize("mode", ["resident", "pinned", "dedup", "window"])
def test_gpu_equivalence(dataset, mode, backend):
    if backend == "cuda":
        pytest.importorskip("cupy")
    root, _ = dataset
    pm = PixelMap(root, device="cuda", backend=backend, window_pages=8,
                  region_pages=2, cache_mib=0.01, reserve_mib=0)
    ids = np.array([0,1,0,1,9,8,8,7,0,1,0,1,6,4,2,3,9])
    plan = pm.prepare(ids, mode=mode)
    for _ in range(2):
        out = list(plan)
        np.testing.assert_array_equal(torch.cat([x.flatten(1) for x,_ in out]).cpu().numpy(),
                                      pm.raw[ids])
        np.testing.assert_array_equal(torch.cat([n for _,n in out]).cpu().numpy(),
                                      pm.lengths[ids])
    if mode == "window":
        assert plan.cache_hits > 0
        assert plan.warm_h2d_bytes < len(ids)*PAGE_BYTES
