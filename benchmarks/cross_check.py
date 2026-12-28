"""Compare the Warp 3-D solver with fields saved by solid_taichi.py (vibrating block, nu = 0.3, 200 steps).

    python benchmarks/solid_taichi.py cpu 6 --out results/solid      (Taichi environment)
    python benchmarks/cross_check.py results/solid
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import warp as wp

from gpumpm import Elastic, MechanicalMPM

DX, CELLS = 1e-3, 8

wp.config.log_level = wp.LOG_WARNING
paths, worst = sorted(Path(sys.argv[1]).glob("check_taichi_*.npz")), 0.0
if not paths:
    sys.exit(f"No check_taichi_*.npz in {sys.argv[1]}")
for path in paths:
    d = np.load(path)
    for device in ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else []):
        m = MechanicalMPM(d["x"], (DX / 2)**3, d["v0"], Elastic(200e9, 0.3, 7850.0), DX, float(d["dt"]),
                     [(2 * CELLS + 6) * DX, (CELLS + 6) * DX, (CELLS + 6) * DX], device)
        m.advance(200)
        x, v, _, H = m.state()
        errors = {k: abs(a - d[k]).max() / abs(d[k]).max() for k, a in (("u", x - d["x"]), ("v", v), ("H", H))}
        print(f"{path.stem} vs Warp {device}: largest relative difference",
              ", ".join(f"{k} {e:.1e}" for k, e in errors.items()))
        worst = np.max([worst, *errors.values()])       # keeps NaN
if not worst < 1e-8:
    sys.exit(f"The solvers differ by {worst:.1e}")
