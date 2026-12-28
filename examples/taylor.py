"""Taylor test: a copper cylinder hits a rigid frictionless wall at 190 m/s.

    python examples/taylor.py --out results/taylor

A quarter of the cylinder is computed, with mirrors for the two cut planes and the wall. The run
stops when the bar starts to move away from the wall. Lengths follow Johnson & Holmquist (1988):
L is the final length, D the diameter at the wall (of the lowest particle layer, 1/4 cell above it),
W the diameter 0.2 L0 above it.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import warp as wp

from gpumpm import COPPER, JohnsonCook, ThermoMechanicalMPM
from gpumpm.scenes import quarter_cylinder, stable_dt

R0, L0, SPEED = 3.8e-3, 25.4e-3, 190.0
EXPERIMENT = dict(L=16.2, D=13.5, W=10.1)       # mm, as quoted in Table I of arXiv:0708.3532
# The linear-hardening law of that paper. It prints 0.157 and 0.425 MPa. The unit must be GPa: copper does
# not yield at 0.157 MPa, and only with GPa do its own results come out.
LINEAR = JohnsonCook(young=117e9, poisson=0.35, rho=8930.0, a=157e6, b=425e6)
CASES = {
    "linear": LINEAR,
    "jc": COPPER,
    "jc_cold": replace(COPPER, work_to_heat=0.0),       # no plastic heating
    "jc_adiabatic": replace(COPPER, conductivity=0.0),  # heating, no conduction
}


def outline(x, ring, layer):
    """Outer surface as (height, radius) per layer, and the free-end height."""
    r = np.hypot(x[:, 1], x[:, 2])
    last, layers = ring.max(), layer.max() + 1
    mean = lambda values, pick: np.bincount(layer[pick], values[pick], layers) / np.bincount(layer[pick], minlength=layers)
    outer, inner = ring == last, ring == last - 1
    edge = 1.5 * mean(r, outer) - 0.5 * mean(r, inner)              # half a ring outside the last ring
    height = mean(x[:, 0], outer)
    axis = mean(x[:, 0], np.ones(len(x), bool))
    return height, edge, 1.5 * axis[-1] - 0.5 * axis[-2]


def measure(x, ring, layer):
    height, edge, top = outline(x, ring, layer)
    at = 0.2 * L0
    if not (np.diff(height) > 0).all() or not height[0] <= at <= height[-1]:
        raise ArithmeticError("The outline folds back or is too short to read the diameter at 0.2 L0")
    return dict(L=1e3 * top, D=2e3 * float(edge[0]), W=2e3 * float(np.interp(at, height, edge)))


def run(metal, cells, device=None, precision="fp64", frames=0, sort_every=200, limit=150e-6,
        courant=0.3, check=1e-6, release=None, **options):
    """`cells` is the number of cells across the radius. The run looks for the rebound every `check` seconds.

    With `release`, the wall is then taken away and the bar flies free until that time.
    """
    dx = R0 / cells
    local, volume, ring, layer = quarter_cylinder(R0, L0, dx / 2)
    pad = 3 * dx
    x = local + pad
    wide = np.ceil(2.4 * cells) * dx
    domain = [np.ceil(L0 / dx) * dx + 2 * pad, wide + 2 * pad, wide + 2 * pad]
    m = ThermoMechanicalMPM(x, volume, [-SPEED, 0, 0], metal, dx, stable_dt(metal, dx, SPEED, courant), domain, device=device,
                 precision=precision, sort_every=sort_every, mirrors=[(d, pad, 1) for d in range(3)], **options)
    chunk, history, shots, solve = max(1, int(check / m.dt)), [], [], 0.0
    start = m.balance()
    while m.time < limit:
        t = time.perf_counter()
        m.advance(chunk, graph=m.device.is_cuda)
        wp.synchronize_device(m.device)
        solve += time.perf_counter() - t
        s = m.state()
        b = m.balance(s)
        y = s[0] - pad
        history.append(dict(time=m.time, kinetic=b["kinetic"], elastic=b["elastic"], heat=b["heat"],
                            momentum=b["momentum"][0], **measure(y, ring, layer)))
        if frames and len(shots) < frames:
            shots.append((m.time, y, s[5], s[6]))
        if b["momentum"][0] > 0:
            if release is None or m.time >= release:
                break
            if len(m.mirrors) == 3:
                m.drop_mirror(0)
    else:
        raise RuntimeError("The bar never rebounded")
    result = dict(cells=cells, dx=dx, particles=m.n, steps=m.step_count, precision=precision, device=str(m.device),
                  solve_seconds=solve, end_time=m.time, **measure(y, ring, layer),
                  max_strain=float(s[5].max()), max_T=float(s[6].max()),
                  kinetic_left=b["kinetic"] / start["kinetic"],
                  energy_kept=(b["kinetic"] + b["elastic"] + b["heat"] / metal.work_to_heat) / start["kinetic"]
                  if metal.work_to_heat else None)
    result["error"] = np.mean([abs(result[k] - v) / v for k, v in EXPERIMENT.items()])
    return result, history, (y, volume, ring, layer, s), shots


def movie(path, cells, device):
    """Cut through the axis, left half coloured by plastic strain and right half by temperature."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image
    blue = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    warm = LinearSegmentedColormap.from_list("warm", ["#fde3d3", "#f9b48a", "#f47230", "#b84a12", "#6e2807"])
    row, _, (_, _, ring, _, _), shots = run(CASES["jc"], cells, device, "fp32", frames=1000)
    images, size = [], (2.6e3 * R0 / cells / 2)
    for t, y, strain, T in [shots[0]] * 4 + shots + [shots[-1]] * 12:
        fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=100, layout="constrained")
        r = np.hypot(y[:, 1], y[:, 2])
        cut = (y[:, 2] < 0.2 * y[:, 1]) | (ring < 3)       # a thin wedge, shown at its true radius
        r[ring == 0] = 0.0                                  # the first ring stands for the axis
        marks = dict(s=(72 * 5.2 / 30 * size * 0.8)**2, marker="s", linewidths=0)
        a = ax.scatter(-1e3 * r[cut], 1e3 * y[cut, 0], c=strain[cut], cmap=blue, vmin=0, vmax=2, **marks)
        b = ax.scatter(1e3 * r[cut], 1e3 * y[cut, 0], c=T[cut], cmap=warm, vmin=294, vmax=520, **marks)
        ax.axhline(0, color="#666666", lw=2)
        ax.set(xlim=(-10, 10), ylim=(-0.5, 27), aspect="equal", xlabel="Radius (mm)", ylabel="Height (mm)",
               title=f"Copper cylinder at 190 m/s, t = {1e6 * t:3.0f} µs")
        ax.spines[["top", "right"]].set_visible(False)
        fig.colorbar(a, ax=ax, location="left", shrink=0.7, label="Plastic strain (left half)")
        fig.colorbar(b, ax=ax, location="right", shrink=0.7, label="Temperature, K (right half)")
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(96, dither=Image.Dither.NONE))
        plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=70, loop=0, optimize=True)
    print(row)
    print(f"{path}  {path.stat().st_size / 1e6:.1f} MB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", type=int, nargs="+", default=[8, 16, 24, 32])
    p.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    p.add_argument("--precision", default="fp32")
    p.add_argument("--device")
    p.add_argument("--out", type=Path, default=Path("results/taylor"))
    p.add_argument("--movie", type=Path, help="only write an animation of the Johnson-Cook case to this file")
    a = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    if a.movie:
        return movie(a.movie, a.cells[0], a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    for case in a.cases:
        rows = []
        for cells in a.cells:
            row, history, (y, volume, ring, layer, s), _ = run(CASES[case], cells, a.device, a.precision)
            rows.append(row)
            print(case, " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        (a.out / f"{case}.json").write_text(json.dumps(dict(rows=rows, history=history), indent=1), encoding="utf8")
        height, edge, _ = outline(y, ring, layer)
        np.savez(a.out / f"{case}.npz", height=height, edge=edge)           # outline of the finest run


if __name__ == "__main__":
    main()
