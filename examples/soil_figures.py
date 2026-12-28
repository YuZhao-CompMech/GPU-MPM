"""Figures and animation for docs/soil.md. Run examples/soil.py column and landslide first. Runs two flows again to get the particles."""
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
import warp as wp

import soil

matplotlib.use("Agg")
import matplotlib.pyplot as plt     # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / "figures"
INK, SOFT, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUES = ["#9ec5f4", "#3987e5", "#104281"]                   # coarse to fine
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})


def load(name):
    return json.loads((soil.OUT / f"{name}.json").read_text(encoding="utf-8"))["runs"]


def surface(run):
    h = np.array(run["heights"])
    return (np.arange(len(h)) + 0.5) * run["cell"], h


def column_figure():
    fig, ax = plt.subplots(figsize=(7.6, 2.9), layout="constrained")
    ax.plot([0, 200, 200], [100, 100, 0], color=SOFT, lw=1, ls=(0, (4, 3)), label="start")
    runs = [r for r in load("column") if r["a"] == 0.5 and r["dilation"] == 0 and r["precision"] == "fp32" and r["courant"] == 0.3
            and abs(r["friction"] - math.tan(math.radians(21.9))) < 1e-9]
    for r, colour in zip(sorted(runs, key=lambda r: -r["dx"]), BLUES):
        x, h = surface(r)
        ax.plot(x * 1e3, h * 1e3, color=colour, lw=2, label=f"MPM, cells of {r['dx'] * 1e3:g} mm")
    x, h = np.loadtxt(soil.OUT / "nguyen2015_profile.csv", delimiter=",", skiprows=3).T
    ax.plot(x, h, "o", color="#eb6834", mec="white", mew=1, ms=7, label="experiment, mean")
    ax.set(xlim=(0, 520), ylim=(0, 112), xlabel="distance from the wall (mm)", ylabel="height (mm)", aspect="equal")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Collapse of a column of aluminium rods, surface at rest", loc="left", fontsize=10.5)
    fig.savefig(FIGURES / "column_collapse.png")


def grids_figure():
    fig, ax = plt.subplots(figsize=(7.6, 2.7), layout="constrained")
    runs = sorted((r for r in load("landslide") if r["courant"] == 0.3), key=lambda r: -r["dx"])
    foot, height = runs[0]["foot"], soil.SLOPE["height"]
    ax.plot([0, soil.SLOPE["crest"], foot], [height, height, 0], color=SOFT, lw=1, ls=(0, (4, 3)), label="start")
    for r, colour in zip(runs, ["#cde2fb", *BLUES]):
        x, h = surface(r)
        ax.plot(x, h, color=colour, lw=2, label=f"cells of {r['dx']:g} m, run-out {r['runout']:.1f} m")
    ax.set(xlim=(0, 70), ylim=(0, 22), xlabel="distance from the back wall (m)", ylabel="height (m)", aspect="equal")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Landslide, surface at rest on four grids", loc="left", fontsize=10.5)
    fig.savefig(FIGURES / "landslide_grids.png")


def picture(shot, first, t, limits, size, unit, colour_by, path=None):
    """One frame: shear strain in colour, or the start layers as bands to show how the soil moved."""
    fig, ax = plt.subplots(figsize=(7.6, 3.0), layout="constrained")
    if colour_by == "strain":
        dots = ax.scatter(shot[:, 0], shot[:, 1], c=shot[:, 2], s=size, lw=0, cmap="Blues", vmin=-0.3, vmax=1.5)
        bar = fig.colorbar(dots, ax=ax, shrink=0.8, pad=0.01, extend="max", boundaries=np.linspace(0, 1.5, 61), ticks=[0, 0.5, 1, 1.5])
        bar.set_label("plastic strain")
        bar.outline.set_visible(False)
    else:
        band = np.floor(first[:, 1] / colour_by).astype(int) % 2
        ax.scatter(shot[:, 0], shot[:, 1], c=np.array(["#b98a55", "#6b4a2b"])[band], s=size, lw=0)
    ax.axhline(0, color=INK, lw=1.5)
    ax.set(xlim=(0, limits[0]), ylim=(-0.02 * limits[1], limits[1]), aspect="equal", xlabel=f"distance ({unit})", ylabel=f"height ({unit})")
    ax.set_title(f"Landslide, plane strain, t = {t:.1f} s", loc="left", fontsize=10.5)
    if path:
        fig.savefig(path)
        plt.close(fig)
        return None
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return image


def animation(dx=0.25, end=9.0, frames=60):
    r, shots, first = soil.landslide(dx, end=end, frames=frames, device="cuda:0" if wp.is_cuda_available() else "cpu", keep=True)
    images = [picture(s, first, l["time"], (68, 22), 3.0, "m", "strain") for s, l in zip(shots, r["log"])]
    palette = images[-1].quantize(128)
    images = [i.quantize(palette=palette, dither=Image.Dither.NONE) for i in images]
    images[0].save(FIGURES / "landslide.gif", save_all=True, append_images=images[1:], loop=0,
                   duration=[600] + [round(1000 * end / frames)] * (frames - 1) + [2000], optimize=True)
    picture(shots[-1], first, end, (68, 22), 3.0, "m", "strain", FIGURES / "landslide_strain.png")
    picture(shots[-1], first, end, (68, 22), 3.0, "m", 2.0, FIGURES / "landslide_layers.png")


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    column_figure()
    grids_figure()
    animation()
