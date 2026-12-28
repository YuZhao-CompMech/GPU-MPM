"""Time the 3-D step before and after optimisation, with a breakdown per kernel.

    python benchmarks/solid_profile.py --out results/solid

A steel block moves at constant speed. Versions:
  v1    baselines/warp_v1: plain MLS-MPM, grid of (momentum, mass) vectors
  v2    src/gpumpm: grid stored by component, factored stencil sums
Particle orders:
  lattice    the generator's order, already local in memory
  shuffled   random order, the worst case that long mixing tends towards
  packed     shuffled, then sort(spread=False): particles of a cell side by side
  spread     shuffled, then sort(): one particle per cell in turn
Kernel times come from CUDA activity timers. Step times are wall clock around synchronised
batches, on CUDA with graph replay.
"""
import argparse
import csv
from collections import defaultdict
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import warp as wp

from gpumpm import MechanicalMPM
from gpumpm.scenes import STEEL, bar, stable_dt

spec = importlib.util.spec_from_file_location("solid_v1", ROOT / "baselines" / "warp_v1" / "solid.py")
v1 = importlib.util.module_from_spec(spec)
sys.modules["solid_v1"] = v1
spec.loader.exec_module(v1)

CASES = [("v1", "lattice"), ("v1", "shuffled"), ("v2", "lattice"), ("v2", "shuffled"),
         ("v2", "packed"), ("v2", "spread")]


def build(version, cells, order, precision, device, threads=1):
    dx = 1e-3
    x, volume, _, domain = bar(2 * cells * dx, cells * dx, dx)
    if order != "lattice":
        x = x[np.random.default_rng(0).permutation(len(x))]
    args = (x, volume, [1.0, 0, 0], STEEL, dx, stable_dt(STEEL, dx, courant=0.2), domain, device, precision)
    m = v1.SolidMPM(*args) if version == "v1" else MechanicalMPM(
        *args, sort_every=None if threads == 1 else 0, threads=threads)
    if order in ("packed", "spread"):
        m.sort(spread=order == "spread")
    return m


def wall_clock(m, budget, graph):
    def batch(steps):
        t = time.perf_counter()
        m.advance(steps, graph=graph)
        wp.synchronize_device(m.device)
        return (time.perf_counter() - t) / steps
    batch(2)
    batch(max(2, int(0.3 / batch(2))) if graph else 1)          # bring the GPU clock up
    steps = int(np.clip(budget / batch(3 if graph else 1), 1, 3000))
    return [1e3 * batch(steps) for _ in range(5)]


def sort_time(m):
    def once():
        wp.synchronize_device(m.device)
        t = time.perf_counter()
        m.sort()
        wp.synchronize_device(m.device)
        return 1e3 * (time.perf_counter() - t)
    return float(np.median([once() for _ in range(6)][1:]))


def first_sort(*case):
    """Median time to sort particles that lie in random order."""
    out = []
    for _ in range(4):
        version, cells, precision, device = case
        m = build(version, cells, "shuffled", precision, device)
        wp.synchronize_device(m.device)
        t = time.perf_counter()
        m.sort()
        wp.synchronize_device(m.device)
        out.append(1e3 * (time.perf_counter() - t))
        del m
    return float(np.median(out[1:]))


def kernel_times(m, steps=20):
    wp.timing_begin(cuda_filter=wp.TIMING_ALL)
    m.advance(steps)
    total = defaultdict(float)
    for r in wp.timing_end():
        name = "clear" if "memset" in r.name else next(
            (k for k in ("p2g", "grid_velocity", "g2p") if k in r.name), "other")
        total[name] += r.elapsed / steps
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", type=int, nargs="+", default=[16, 32, 48])
    p.add_argument("--precision", nargs="+", default=["fp64", "fp32"])
    p.add_argument("--budget", type=float, default=0.3, help="seconds per batch")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, nargs="+", default=[1], help="CPU threads, v2 only")
    p.add_argument("--orders", nargs="+", help="limit the particle orders")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    a.out.mkdir(parents=True, exist_ok=True)
    cuda, rows = a.device != "cpu", []
    cases = [(c, q, v, o, n) for c in a.cells for q in a.precision for v, o in CASES for n in a.threads
             if (not a.orders or o in a.orders) and (n == 1 or v == "v2")]
    for cells, precision, version, order, threads in cases:
        m = build(version, cells, order, precision, a.device, threads)
        t = wall_clock(m, a.budget, graph=cuda)
        parts = kernel_times(m) if cuda else {}
        m.state()
        rows.append(dict(device=a.device.split(":")[0], version=version, precision=precision, order=order,
                         **({} if cuda else {"threads": threads}),
                         particles=m.n, ms_median=round(float(np.median(t)), 4), ms_min=round(min(t), 4),
                         ms_max=round(max(t), 4),
                         **{k: round(parts.get(k, 0.0), 4) for k in ("clear", "p2g", "grid_velocity", "g2p")},
                         sort_ms=round(sort_time(m), 3) if order == "spread" else "",
                         first_sort_ms=round(first_sort(version, cells, precision, a.device), 3) if order == "spread" else "",
                         ms_batches=" ".join(f"{q:.4f}" for q in t)))
        print(*rows[-1].values(), flush=True)
        del m
    with open(a.out / f"profile_{a.device.split(':')[0]}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
