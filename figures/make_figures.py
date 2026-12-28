"""Draw all README figures from the files in results/. No simulation is run here.

    python figures/make_figures.py
"""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gpumpm.analytic import slab, struck_bar
from gpumpm.scenes import STEEL

EXPERIMENT = dict(L=16.2, D=13.5, W=10.1)                  # mm, Taylor test, see examples/taylor.py

VAL, OUT = ROOT / "results" / "validation", ROOT / "figures"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
STEPS = ["#84b9f3", "#257de0", "#0f4a96"]                 # one hue, light to dark, for ordered times
HEAT = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": SOFT, "axes.edgecolor": "#bdbdbd", "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False, "savefig.dpi": 200,
})


def rows(name):
    return json.loads((VAL / f"{name}.json").read_text(encoding="utf8"))


def table(path):
    with open(ROOT / "results" / path, newline="") as f:
        return [{k: float(v) if v and k not in ("framework", "target", "mode", "device", "version", "precision", "order", "ms_batches")
                 else v for k, v in r.items()} for r in csv.DictReader(f)]


def slope(ax, x, y, order, text):
    """Dashed reference line of a given convergence order through (x[0], y)."""
    x = np.array([x[0], x[-1]], float)
    line = y * (x / x[0])**-order
    ax.plot(x, line, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.annotate(text, (x[1], line[1]), xytext=(-12, 0), textcoords="offset points", color=SOFT, ha="right", va="center")


def heat():
    d = np.load(VAL / "slab.npz")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    ax = axes[0]
    fine = np.linspace(0, 0.05, 400)
    for t, c in zip(d["times"], STEPS):
        ax.plot(1e3 * fine, slab(fine, t, 0.05, float(d["diffusivity"]), 293.15, 500.0), color=c, label=f"{t:g} s")
        ax.plot(1e3 * d["x"][::2], d[f"T_{t}"][::2], "o", ms=6, mfc=c, mec="white", mew=1.2)
    ax.set(title="Copper slab, one face jumps to 500 K", xlabel="Distance from the hot face (mm)",
           ylabel="Temperature (K)", xlim=(0, 50), ylim=(285, 505))
    ax.legend(title="Lines: series solution\nDots: MPM, 50 cells", loc="upper right")

    ax, p = axes[1], np.load(VAL / "plate.npz")
    line = 1e3 * p["line"]
    image = ax.contourf(line, line, p["T"].T, levels=np.arange(290, 371, 5), cmap=HEAT)
    ax.set(title="Heated plate, steady state", xlabel="x (mm)", ylabel="y (mm)", aspect="equal")
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Temperature (K)", ticks=np.arange(290, 371, 20)).outline.set_visible(False)

    ax, s, q = axes[2], [r for r in rows("slab") if r["time"] == 0.5], rows("plate")
    ax.loglog([r["cells"] for r in q], [r["max_error"] for r in q], "o-", color=BLUE, ms=7, mec="white", label="Plate, largest nodal error")
    ax.loglog([r["cells"] for r in s], [r["rms"] for r in s], "o-", color=ORANGE, ms=7, mec="white", label="Slab at 0.5 s, RMS error")
    slope(ax, [10, 60], 0.75, 2, "second order")
    ax.set(title="Error falls with the square of the cell size", xlabel="Cells across the domain", ylabel="Error (K)")
    ax.set_xticks([10, 20, 40, 80], ["10", "20", "40", "80"])
    ax.minorticks_off()
    ax.legend(loc="upper right")
    fig.savefig(OUT / "heat_validation.png")


def wave():
    d, r = np.load(VAL / "bar.npz"), rows("bar")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    ax, X = axes[0], np.linspace(0, 0.4, 2000)
    for t, c in zip(d["snapshots"], STEPS):
        ax.plot(1e3 * X, -STEEL.young * struck_bar(X, t, 0.4, 0.1, STEEL.bar_speed, 10.0)[1] / 1e6, color=SOFT, lw=1.2)
        ax.plot(1e3 * d["X"], -d[f"s_{t:.6f}"] / 1e6, color=c, label=f"{1e6 * t:.0f} µs")
    ax.set(title="Pulse travelling along the bar", xlabel="Position (mm)", ylabel="Axial compression (MPa)",
           xlim=(0, 400), ylim=(-70, 330))
    ax.legend(title="Thin grey: D'Alembert\nColour: MPM", loc="upper right", ncols=3)

    ax = axes[1]
    ax.plot(1e6 * d["clock"], -d["exact"] / 1e6, color=SOFT, lw=1.2, label="Theory")
    ax.plot(1e6 * d["clock"], -d["stress"] / 1e6, color=BLUE, label="MPM, 256 cells")
    last = [q for q in r if q["precision"] == "fp64"][-1]
    ax.annotate(f"plateau {last['plateau_MPa']:.1f} MPa\ntheory {last['theory_MPa']:.1f} MPa", (49, 198), xytext=(49, 120),
                ha="center", va="center")
    ax.set(title="Stress at a gauge 250 mm from the struck end", xlabel="Time (µs)", ylabel="Axial compression (MPa)",
           xlim=(0, 75), ylim=(-70, 330))
    ax.legend(loc="upper left")

    ax, w = axes[2], rows("wave")
    n = [q["cells"] for q in w]
    for key, c, label in (("fp32_textbook", ORANGE, "FP32, storing x and F"), ("fp64", BLUE, "FP64"),
                          ("fp32", AQUA, "FP32, storing u and F − I")):
        ax.loglog(n, [q[key] for q in w], "o-" if key != "fp32" else "o", color=c, ms=7 if key != "fp32" else 5,
                  mec="white" if key != "fp32" else c, label=label, zorder=3 if key == "fp32" else 2)
    ax.set(title="Standing wave: FP32 needs the right variables", xlabel="Cells along the bar", ylabel="Relative displacement error")
    ax.set_xticks(n, [str(k) for k in n])
    ax.minorticks_off()
    ax.legend(loc="best")
    fig.savefig(OUT / "bar_validation.png")


def speed():
    gpu = table("solid/profile_cuda.csv")
    big = max(r["particles"] for r in gpu)
    pick = lambda v, p, o, n=big: next(r for r in gpu if (r["version"], r["precision"], r["order"], r["particles"]) == (v, p, o, n))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), layout="constrained", width_ratios=(1.05, 1))
    ax = axes[0]
    bars = [("FP64, first version", pick("v1", "fp64", "lattice")), ("FP64, optimised", pick("v2", "fp64", "spread")),
            ("FP32, first version", pick("v1", "fp32", "lattice")), ("FP32, optimised", pick("v2", "fp32", "spread"))]
    y = np.array([3.3, 2.5, 1.2, 0.4])
    gap = 0.004 * bars[0][1]["ms_median"]
    for i, (name, r) in enumerate(bars):
        left = 0.0
        for key, c, label in (("p2g", BLUE, "Particles to grid"), ("g2p", ORANGE, "Grid to particles")):
            ax.barh(y[i], r[key] - gap, left=left, height=0.5, color=c, label=label if i == 0 else None)
            left += r[key]
        ax.annotate(f"{r['ms_median']:.1f} ms", (r["ms_median"], y[i]), xytext=(6, 0), textcoords="offset points", va="center")
    ax.set_yticks(y, [b[0] for b in bars])
    ax.set(title=f"One step with {big / 1e6:.2f} million particles", xlabel="Time per step (ms)",
           xlim=(0, 1.14 * bars[0][1]["ms_median"]))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.legend(loc="lower right")

    ax = axes[1]
    cpu = [r for r in table("solid/profile_cpu.csv") if (r["version"], r["precision"]) == ("v2", "fp64")]
    one = [r for r in cpu if r["threads"] == 1]
    best = [min((r for r in cpu if r["particles"] == n["particles"]), key=lambda r: r["ms_median"]) for n in one]
    lines = [("CPU, 1 thread, FP64", one, "#9a9a9a"), ("CPU, 6 cores, FP64", best, SOFT),
             ("GPU, first version, FP64", [r for r in gpu if (r["version"], r["precision"], r["order"]) == ("v1", "fp64", "lattice")], ORANGE),
             ("GPU, optimised, FP64", [r for r in gpu if (r["version"], r["precision"], r["order"]) == ("v2", "fp64", "spread")], BLUE),
             ("GPU, optimised, FP32", [r for r in gpu if (r["version"], r["precision"], r["order"]) == ("v2", "fp32", "spread")], AQUA)]
    for label, data, c in lines:
        n = np.array([r["particles"] for r in data])
        rate = n / np.array([r["ms_median"] for r in data]) / 1e3
        ax.loglog(n, rate, "o-", color=c, ms=7, mec="white")
        lift = {SOFT: -5, ORANGE: 3}.get(c, 0)                  # these two lines end close together
        ax.annotate(label, (n[-1], rate[-1]), xytext=(8, lift), textcoords="offset points", va="center")
    ax.set(title="Throughput", xlabel="Particles", ylabel="Million particle updates per second", xlim=(5e4, 2.4e7), ylim=(3, 400))
    ax.set_xticks([1e5, 1e6], ["100 thousand", "1 million"])
    ax.set_yticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
    ax.minorticks_off()
    fig.savefig(OUT / "performance.png")


def metal():
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), layout="constrained")
    ax, d = axes[0], np.load(VAL / "yield.npz")
    t, slow, fast = float(d["time"]), float(d["plastic_speed"]), float(d["elastic_speed"])
    edges = 1e3 * np.array([0, slow * t, slow * t, fast * t, fast * t, 0.05])
    level = np.repeat([float(d["plateau"]), float(d["elastic_limit"]), 0.0], 2) / 1e6
    ax.plot(edges, level, color=SOFT, lw=1.2, label="Theory")
    ax.plot(1e3 * d["X"], d["stress"] / 1e6, color=BLUE, label="MPM, 400 cells")
    ax.annotate("plastic wave", (0.5e3 * slow * t, 740), xytext=(0, -16), textcoords="offset points", ha="center", color=SOFT)
    ax.annotate("elastic wave", (1e3 * fast * t, 340), xytext=(8, 0), textcoords="offset points", va="center", color=SOFT)
    ax.set(title="Copper plate against a wall at 20 m/s", xlabel="Distance from the wall (mm)",
           ylabel="Axial compression (MPa)", xlim=(0, 50), ylim=(-40, 900))
    ax.legend(loc="upper right")
    ax, r = axes[1], rows("moving")
    n = [q["cells"] for q in r]
    for key, c, label in (("rest", BLUE, "At rest"), ("flight", ORANGE, "Flying diagonally"), ("spin", AQUA, "Spinning")):
        ax.loglog(n, [q[key] for q in r], "o-", color=c, ms=7, mec="white", label=label)
    slope(ax, n, 0.75 * r[0]["rest"], 2, "second order")
    ax.set(title="Heat conduction on moving particles", xlabel="Cells across the block", ylabel="RMS temperature error (K)")
    ax.set_xticks(n, [str(k) for k in n])
    ax.minorticks_off()
    ax.legend(loc="upper right")
    fig.savefig(OUT / "metal_validation.png")


def taylor():
    case = {k: json.loads((ROOT / f"results/taylor/{k}.json").read_text(encoding="utf8")) for k in ("linear", "jc")}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained", width_ratios=(1.1, 1, 1))
    ax = axes[0]
    for key, c, label, side in (("jc", ORANGE, "Johnson-Cook", 1), ("linear", BLUE, "Linear hardening", 1)):
        d = np.load(ROOT / f"results/taylor/{key}.npz")
        h, r = np.concatenate([[0], d["height"], [case[key]["rows"][-1]["L"] / 1e3] * 2]), np.concatenate([d["edge"][:1], d["edge"], d["edge"][-1:], [0]])
        ax.plot(1e3 * r, 1e3 * h, color=c, label=label)
        ax.plot(-1e3 * r, 1e3 * h, color=c)
    ax.plot([-3.8, -3.8, 3.8, 3.8], [0, 25.4, 25.4, 0], color="#bdbdbd", lw=1.2, ls=(0, (6, 4)), label="Before impact")
    e = EXPERIMENT
    ax.plot([0, -e["D"] / 2, e["D"] / 2, -e["W"] / 2, e["W"] / 2], [e["L"], 0, 0, 5.08, 5.08], "o", ms=8, color=INK, mec="white",
            label="Experiment", zorder=5, clip_on=False)
    ax.set(title="Final shape", xlabel="Radius (mm)", ylabel="Height above the wall (mm)", xlim=(-9, 9), ylim=(0, 34), aspect="equal")
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.spines.left.set_bounds(0, 27)
    ax.legend(loc="upper center", ncols=2, fontsize=9)

    ax, h = axes[1], case["jc"]["history"]
    t = np.array([0] + [q["time"] for q in h]) * 1e6
    start = 0.5 * 8930 * np.pi / 4 * 3.8e-3**2 * 25.4e-3 * 190**2
    kinetic = np.array([start] + [q["kinetic"] for q in h])
    work = np.array([0] + [q["heat"] / 0.9 for q in h])
    elastic = np.array([0] + [q["elastic"] for q in h])
    for y, c, label in ((kinetic, BLUE, "Kinetic"), (work, ORANGE, "Plastic work"), (elastic, AQUA, "Elastic (isothermal)"), (kinetic + work + elastic, SOFT, "Sum")):
        ax.plot(t, 100 * y / start, color=c, label=label, lw=2 if c != SOFT else 1.2)
    ax.set(title="Energy estimate, Johnson-Cook", xlabel="Time (µs)", ylabel="Share of the impact energy (%)", xlim=(0, t[-1]), ylim=(0, 105))
    ax.legend(loc="center right")

    ax = axes[2]
    for key, dash, word in (("linear", "-", "linear"), ("jc", (0, (4, 2)), "Johnson-Cook")):
        r = case[key]["rows"]
        for name, c, text in (("L", BLUE, "Length"), ("D", ORANGE, "Diameter at the wall"), ("W", AQUA, "Diameter at 0.2 L₀")):
            y = [100 * (q[name] / e[name] - 1) for q in r]
            ax.plot([q["cells"] for q in r], y, "o", ls=dash, color=c, ms=7, mec="white", label=text if key == "linear" else None)
    ax.axhline(0, color=INK, lw=1)
    ax.annotate("solid: linear hardening\ndashed: Johnson-Cook", (0.98, 0.03), xycoords="axes fraction", ha="right", va="bottom", color=SOFT)
    ax.set(title="Difference from the experiment", xlabel="Cells across the radius", ylabel="Difference (%)", ylim=(-13, 15))
    ax.set_xticks([8, 16, 24, 32])
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(OUT / "taylor_validation.png")


if __name__ == "__main__":
    for draw in (heat, wave, metal, taylor, speed):
        if len(sys.argv) < 2 or draw.__name__ in sys.argv[1:]:
            draw()
