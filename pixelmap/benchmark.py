"""Reproducible loader benchmark; no model training is timed."""
import argparse
import csv
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .core import PixelMap, PAGE_BYTES, MIB


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--backend", default="auto", choices=["auto", "torch", "cuda"])
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--region", type=int, default=256)
    p.add_argument("--cache-mib", type=float, default=6)
    p.add_argument("--resident-mib", type=float, default=256)
    p.add_argument("--pages", type=int, default=8192)
    p.add_argument("--repeat", type=int, default=7)
    p.add_argument("--output", type=Path, default=Path("pixelmap_benchmark.csv"))
    args = p.parse_args()
    if min(args.window, args.region, args.pages, args.repeat) <= 0:
        p.error("window, region, pages and repeat must be positive")

    pm = PixelMap(args.root, device=args.device, backend=args.backend,
                  region_pages=args.region, window_pages=args.window,
                  cache_mib=args.cache_mib, resident_mib=args.resident_mib)
    gpu = pm.device.type == "cuda"
    def sync():
        if gpu:
            torch.cuda.synchronize(pm.device)

    rng = np.random.default_rng(42)
    n = min(pm.n, args.pages)
    rp = pm.region_pages
    region_order = []
    remaining = n
    for r in rng.permutation(pm.regions):
        pages = rng.permutation(np.arange(r*rp, min((r+1)*rp, pm.n)))
        take = min(remaining, len(pages))
        region_order.append(pages[:take])
        remaining -= take
        if not remaining:
            break
    hot = rng.integers(0, min(pm.n, rp*4), size=n, dtype=np.int64)
    cold = rng.random(n) < 0.1
    hot[cold] = rng.integers(0, pm.n, size=int(cold.sum()))
    orders = {
        "sequential": np.arange(n),
        "global_random": rng.choice(pm.n, size=n, replace=False),
        "region_random": np.concatenate(region_order),
        "hot_cold": hot,
    }
    modes = ["pinned", "dedup", "window"] if gpu else ["cpu"]
    if gpu and pm.raw.nbytes <= min(pm.resident_budget, pm._available()):
        modes.append("resident")

    def execute(plan, audit=False):
        cursor = 0
        sync()
        start = time.perf_counter()
        for x, lengths in plan:
            if audit:
                ids = order[cursor:cursor+len(x)]
                np.testing.assert_array_equal(x.cpu().numpy().reshape(-1, PAGE_BYTES),
                                              pm.raw[ids])
                np.testing.assert_array_equal(lengths.cpu().numpy(), pm.lengths[ids])
                cursor += len(x)
        sync()
        return time.perf_counter() - start

    rows = []
    for access, order in orders.items():
        plans, setup = {}, {}
        for mode in modes:
            # Charge resident preload to each independent cold measurement.
            if mode == "resident":
                pm._resident = None
            sync()
            start = time.perf_counter()
            plan = pm.prepare(order, mode=mode)
            sync()
            setup[mode] = time.perf_counter()-start
            plans[mode] = plan
            execute(plan, audit=True)
            execute(plan)
        timings = {m: [] for m in modes}
        for _ in range(args.repeat):
            for mode in rng.permutation(modes):
                timings[mode].append(execute(plans[mode]))
        for mode, plan in plans.items():
            dt = statistics.median(timings[mode])
            mib = plan.source_bytes/MIB
            row = dict(access=access, mode=mode, backend=pm.backend,
                       mib_s=mib/dt, cold_mib_s=mib/(dt+setup[mode]),
                       setup_ms=setup[mode]*1000, pass_ms=dt*1000,
                       min_ms=min(timings[mode])*1000,
                       max_ms=max(timings[mode])*1000,
                       hit_pct=100*plan.cache_hits/plan.requests,
                       cache_mib=plan.cache_bytes/MIB,
                       warm_payload_h2d_mib=plan.warm_h2d_bytes/MIB,
                       cold_payload_h2d_mib=plan.cold_h2d_bytes/MIB,
                       metadata_kib=plan.metadata_bytes/1024,
                       metadata_preloaded=plan.metadata_preloaded)
            rows.append(row)
            print(f"{access:15s} {mode:9s} {row['mib_s']:10.2f} MiB/s "
                  f"cold {row['cold_mib_s']:9.2f} MiB/s")
        del plans, plan
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("INTEGRITY AUDIT: PASS")
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
