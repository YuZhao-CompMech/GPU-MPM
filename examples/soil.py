"""Soil flows in plane strain: collapse of a column of rods against an experiment, and a landslide on several grids.

    python examples/soil.py column [--quick]
    python examples/soil.py landslide [--quick]
    python examples/soil.py transfers           what the way to the grid and back costs, without any stress

Raw results go to results/soil. docs/soil.md explains the numbers.
"""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np
import warp as wp

from gpumpm import DruckerPrager, Elastic, MechanicalMPM
from gpumpm.scenes import box, stable_dt

OUT = Path(__file__).resolve().parents[1] / "results" / "soil"
G = 9.81

# Aluminium rods, C. T. Nguyen, H. H. Bui, R. Fukagawa, "Failure mechanism of true 2D granular flows",
# J. Chem. Eng. Japan 48 (2015) 395-402, doi:10.1252/jcej.14we358, Table 1. They give 5 to 7 degrees for the dilation
# angle. The reference run has none, because rods that flow for a long time cannot keep dilating.
RODS = DruckerPrager(young=5.84e6, poisson=0.3, rho=20.4e3 / G, friction=21.9)
COLUMN_HEIGHT = 0.1

# The landslide is a made-up slope with round numbers for a weak soil, not a real site.
SOIL = DruckerPrager(young=10e6, poisson=0.3, rho=1900.0, friction=20.0, cohesion=5e3)
SLOPE = dict(height=20.0, crest=20.0, angle=45.0)
BED_FRICTION = math.tan(math.radians(20.0))


def measured(a):
    """Final run-out d / d0 and height h / h0 on hard ground for the aspect ratio a = h0 / d0, equations 1 and 2.

    For a = 0.5 it is the text to their figure 12: about 475 mm for a column of 200 mm x 100 mm, with its height kept.
    """
    if a == 0.5:
        return 2.375, 1.0
    return 1 + (3.25 * a**0.96 if a < 1.5 else 3.80 * a**0.73), min(1.0, 1 / (1.42 * a ** (2 / 3)))


def release(outline, width, height, reach, material, dx, friction, speed, device, precision, courant=0.3, **options):
    """Soil below z = outline(x) for 0 < x < width at rest on the floor z = 0, with a smooth wall at x = 0.

    It starts with the stress of its own weight, column by column, so a steep face begins to move at once.
    """
    low = 3 * dx
    x, volume = box([low] * 3, [low + width, 2 * low, low + height], dx)            # three cells thick
    top = outline(x[:, 0] - low)
    x, top = x[x[:, 2] - low < top], top[x[:, 2] - low < top]
    history = material.at_rest(material.rho * G * (top - x[:, 2] + low))
    domain = np.array([2 * low + reach, 3 * low, 2 * low + 1.2 * height])
    solver = MechanicalMPM(x, volume, 0.0, material, dx, stable_dt(material, dx, speed, courant), np.ceil(domain / dx - 1e-9) * dx,
                           device, precision, sort_every=200, gravity=[0, 0, -G], floor=(2, low, friction), history=history,
                           mirrors=[(0, low, 1), (1, low, 1), (1, 2 * low, -1)], **options)
    return solver, low


def profile(volume, x, low, cell):
    """Height of the soil over x, from the volume in slices of width `cell`."""
    slices = np.floor((x[:, 0] - low) / cell + 1e-9).astype(int)
    return np.bincount(slices, volume) / (cell * low)


def height_at(x, heights, cell):
    """Heights between the slice centres. Up to the first centre the height is constant, beyond the soil it is zero."""
    return np.interp(x, (np.arange(len(heights) + 1) + 0.5) * cell, np.append(heights, 0.0))


def edge(heights, cell, thin):
    """Where the height first falls below `thin`, linear between slice centres."""
    i = int(np.argmax(np.append(heights, 0.0) < thin))
    if i == 0:
        return 0.0
    after = heights[i] if i < len(heights) else 0.0
    return cell * (i - 0.5 + (heights[i - 1] - thin) / (heights[i - 1] - after))


def follow(solver, low, cell, thin, end, frames, keep=False):
    """Advance to `end` and record front, energies and, on request, the particles of one layer."""
    steps = max(1, round(end / frames / solver.dt))
    log, shots, first = [], [], solver.state()[0]
    layer = first[:, 1] < low + 0.5 * solver.dx
    start = time.perf_counter()
    for i in range(frames + 1):
        s = solver.state()
        J = solver.material.jacobian(*s[3:])
        heights = profile(solver.volume0 * J, s[0], low, cell)          # the volume that the soil fills now
        b = solver.balance(s)
        log.append(dict(time=solver.time, front=edge(heights, cell, thin), farthest=float(s[0][:, 0].max() - low),
                        height=float(heights[0]), swell=[float(J.min()), float(np.average(J, weights=solver.volume0)), float(J.max())], kinetic=b["kinetic"], elastic=b["elastic"], potential=b["potential"],
                        fastest=float(np.sqrt((s[1] ** 2).sum(axis=1)).max())))
        if keep:
            shots.append(np.column_stack([s[0][layer][:, [0, 2]] - low, s[-1][layer]]).astype(np.float32))
        if i < frames:
            solver.advance(steps)
    return dict(log=log, heights=heights.tolist(), cell=cell, particles=len(first), dx=solver.dx, dt=solver.dt,
                steps=frames * steps, seconds=time.perf_counter() - start), np.array(shots), first[layer][:, [0, 2]] - low


def column(a, dx, friction=math.tan(math.radians(RODS.friction)), material=RODS, end=0.8, device=None, precision="fp64", courant=0.3, **options):
    width = COLUMN_HEIGHT / a
    solver, low = release(lambda x: np.full_like(x, COLUMN_HEIGHT), width, COLUMN_HEIGHT, (measured(a)[0] + 2.5) * width,
                          material, dx, friction, 2.0, device, precision, courant)
    out, shots, first = follow(solver, low, 0.005, 0.003, end, 16, **options)       # 3 mm: one thick rod
    out.update(a=a, width=width, friction=friction, dilation=material.dilation, precision=precision, courant=courant,
               runout=out["log"][-1]["farthest"] / width, left=out["log"][-1]["height"] / COLUMN_HEIGHT)
    if a == 0.5:                                                    # the paper shows the final surface of this case
        x, h = np.loadtxt(OUT / "nguyen2015_profile.csv", delimiter=",", skiprows=3).T / 1e3
        miss = height_at(x, out["heights"], out["cell"]) - h
        out.update(surface_error=float(np.sqrt(np.mean(miss**2))), largest_error=float(abs(miss).max()), measured_front=float(np.interp(-0.003, -h, x)))
    return out, shots, first


def landslide(dx, end=15.0, frames=30, material=SOIL, friction=BED_FRICTION, device=None, precision="fp32", courant=0.3, **options):
    foot = SLOPE["crest"] + SLOPE["height"] / math.tan(math.radians(SLOPE["angle"]))

    def outline(x):
        return np.minimum(SLOPE["height"], (foot - x) * math.tan(math.radians(SLOPE["angle"])))

    solver, low = release(outline, foot, SLOPE["height"], 2.5 * foot, material, dx, friction, 15.0, device, precision, courant)
    out, shots, first = follow(solver, low, 1.0, 0.5, end, frames, **options)
    out.update(foot=foot, friction=friction, precision=precision, courant=courant, runout=out["log"][-1]["front"] - foot)
    return out, shots, first


def transfers(cells, steps, height=24):
    """Energy left of a shear wave of `cells` cells after `steps` steps without stress and almost without motion."""
    x, volume = box([3, 3, 3], [6, 6, 3 + height], 1.0)
    k, small = 2 * math.pi / cells, 1e-6
    v, C = np.zeros_like(x), np.zeros((len(x), 3, 3))
    v[:, 0], C[:, 0, 2] = small * np.cos(k * (x[:, 2] - 3)), -small * k * np.sin(k * (x[:, 2] - 3))
    solver = MechanicalMPM(x, volume, v, Elastic(1e-12, 0.0, 1.0), 1.0, 20.0 / steps, [9, 9, height + 6], "cpu",
                           mirrors=[(2, 3, 1), (2, 3 + height, -1)])
    solver.C.assign(C[solver.origin.numpy()])
    start = solver.balance()["kinetic"]
    solver.advance(steps)
    return solver.balance()["kinetic"] / start


def column_runs(quick):
    for a in (0.5, 1.0, 2.0):
        for dx in (0.005, 0.0025) if quick else (0.005, 0.0025, 0.00125):
            yield a, dx, {}
    if not quick:                           # what the paper leaves open, on the middle grid
        for friction in (0.2, 0.3, 0.6, 1.0):
            yield 0.5, 0.0025, dict(friction=friction)
        for dilation in (3.0, 6.0):
            yield 0.5, 0.0025, dict(material=replace(RODS, dilation=dilation))
        yield 0.5, 0.0025, dict(precision="fp64")
        for courant in (0.15, 0.075):
            yield 0.5, 0.0025, dict(courant=courant)


def landslide_runs(quick):
    """Grids, and then the same grids with shorter steps."""
    for dx in (1.0, 0.5) if quick else (1.0, 0.5, 0.25, 0.125):
        yield dx, 0.3
    if not quick:
        for dx in (1.0, 0.5, 0.25):
            yield dx, 0.15
            yield dx, 0.075
        yield 0.125, 0.15


def show(name, r):
    last = r["log"][-1]
    print(f"{name}: {r['particles']} particles, {r['steps']} steps, {r['seconds']:.0f} s. front {last['front']:.4g} m, farthest "
          f"{last['farthest']:.4g} m, height at wall {last['height']:.4g} m, kinetic {last['kinetic']:.2e} of "
          f"{max(l['kinetic'] for l in r['log']):.2e} J", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", choices=["column", "landslide", "transfers"])
    parser.add_argument("--quick", action="store_true", help="coarse grids only")
    parser.add_argument("--device")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    if args.case == "transfers":
        for cells in (48, 24, 12, 8):
            print(f"wave of {cells} cells: {transfers(cells, 200):.1%} of the energy left after 200 steps, "
                  f"{transfers(cells, 400):.1%} after 400 steps in the same time")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda:0" if wp.is_cuda_available() else "cpu")
    runs = []
    if args.case == "column":
        for a, dx, change in column_runs(args.quick):
            r, _, _ = column(a, dx, device=device, **{"precision": "fp32", **change})
            far, left = measured(a)
            error = f", surface error {r['surface_error'] * 1e3:.1f} mm" if a == 0.5 else ""
            show(f"a = {a}, dx = {dx * 1e3:g} mm, bed friction {r['friction']:.2f}, dilation {r['dilation']:g}, {r['precision']}, "
                 f"Courant number {r['courant']}: "
                 f"d / d0 = {r['runout']:.2f} (experiment {far:.2f}), h / h0 = {r['left']:.2f} ({left:.2f}){error}", r)
            runs.append(r)
    else:
        for dx, courant in landslide_runs(args.quick):
            r, _, _ = landslide(dx, courant=courant, device=device)
            show(f"dx = {dx} m, Courant number {courant}, run-out {r['runout']:.2f} m", r)
            runs.append(r)
    (args.out / f"{args.case}.json").write_text(json.dumps(dict(device=wp.get_device(device).name, runs=runs), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
