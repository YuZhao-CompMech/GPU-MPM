"""Time an FP32 step with u and H = F - I against one with the textbook x and F, in alternating batches.

    python benchmarks/form_cost.py --out results/solid/forms.csv

The steel block and time step of solid_profile.py at 1.77 million particles, sorted, with graph replay on CUDA.
"""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import warp as wp

from gpumpm import MechanicalMPM
from gpumpm.scenes import STEEL, bar, stable_dt

DX, STEPS, PAIRS = 1e-3, 40, 12


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", type=int, default=48)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    x, volume, _, domain = bar(2 * a.cells * DX, a.cells * DX, DX)
    x = x[np.random.default_rng(0).permutation(len(x))]
    solvers = {form: MechanicalMPM(x, volume, [1.0, 0, 0], STEEL, DX, stable_dt(STEEL, DX, courant=0.2), domain, a.device,
                              "fp32", form=form) for form in "HF"}

    def batch(m):
        wp.synchronize_device(m.device)
        t = time.perf_counter()
        m.advance(STEPS, graph=m.device.is_cuda)
        wp.synchronize_device(m.device)
        return 1e3 * (time.perf_counter() - t) / STEPS
    for m in solvers.values():
        batch(m)
    rows = []
    for i in range(PAIRS):
        ms = {form: batch(solvers[form]) for form in ("HF", "FH")[i % 2]}
        rows.append(dict(particles=len(x), steps=STEPS, ms_H=round(ms["H"], 4), ms_F=round(ms["F"], 4)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    ratio = [r["ms_H"] / r["ms_F"] for r in rows]
    print(f"H {np.median([r['ms_H'] for r in rows]):.3f} ms, F {np.median([r['ms_F'] for r in rows]):.3f} ms, "
          f"median ratio of the pairs {np.median(ratio):.3f} ({min(ratio):.3f} to {max(ratio):.3f})")


if __name__ == "__main__":
    main()
