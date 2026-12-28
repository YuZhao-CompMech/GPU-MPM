"""Taichi side of the 3-D comparison. Uses the same block and time step as solid_profile.py.

    python benchmarks/solid_taichi.py cpu 6 --out results/solid
"""
import argparse
import csv
import importlib.util
import math
from pathlib import Path
import sys
import time

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baselines" / "taichi"))
from solid import SolidMPM

E, RHO, DX = 200e9, 7850.0, 1e-3


def block(cells):
    """Same lattice as gpumpm.scenes.bar(2 * cells * dx, cells * dx, dx), without importing Warp."""
    axes = [3 * DX + (np.arange(2 * n) + 0.5) * DX / 2 for n in (2 * cells, cells, cells)]
    x = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return x, (DX / 2)**3, tuple(n + 7 for n in (2 * cells, cells, cells))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target", choices=("cpu", "cuda"))
    p.add_argument("threads", type=int, nargs="?", default=1)
    p.add_argument("--cells", type=int, nargs="+", default=[16, 32, 48])
    p.add_argument("--budget", type=float, default=0.5)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    extra = {"device_memory_GB": 2.0} if a.target == "cuda" else {"cpu_max_num_threads": a.threads}
    ti.init(arch=getattr(ti, a.target), enable_fallback=False, default_fp=ti.f64, fast_math=False,
            offline_cache=False, log_level=ti.ERROR, **extra)
    dt = 0.2 * DX / math.sqrt(E / RHO)
    a.out.mkdir(parents=True, exist_ok=True)

    # Vibrating block for the field cross-check
    x, vol, shape = block(8)
    v = np.zeros_like(x)
    v[:, 0] = 5 * np.cos(np.pi * (x[:, 0] - 3 * DX) / (16 * DX))
    m = SolidMPM(x, vol, v, E, 0.3, RHO, DX, dt / 1.2, shape)
    for _ in range(200):
        m.step()
    label = f"taichi_{a.target}{a.threads if a.target == 'cpu' else ''}"
    np.savez(a.out / f"check_{label}.npz", x=x, v0=v, dt=dt / 1.2, u=m.u.to_numpy(), v=m.v.to_numpy(), H=m.H.to_numpy())

    rows = []
    for cells in a.cells:
        x, vol, shape = block(cells)
        m = SolidMPM(x, vol, [1.0, 0, 0], E, 0.0, RHO, DX, dt, shape)
        for _ in range(3):
            m.step()
        ti.sync()
        t = time.perf_counter()
        m.step()
        ti.sync()
        steps = int(np.clip(a.budget / (time.perf_counter() - t), 1, 2000))
        out = []
        for _ in range(5):
            t = time.perf_counter()
            for _ in range(steps):
                m.step()
            ti.sync()
            out.append((time.perf_counter() - t) / steps * 1e3)
        rows.append(dict(device=a.target, threads=a.threads, particles=m.n, precision="fp64", order="lattice",
                         ms_median=round(float(np.median(out)), 4), ms_min=round(min(out), 4), ms_max=round(max(out), 4)))
        print(rows[-1], flush=True)
    with open(a.out / f"timing_{label}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
