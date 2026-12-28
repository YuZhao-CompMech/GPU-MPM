"""Two soft elastic balls hit off-centre, on the GPU. Writes an animation and a conservation report.

    python examples/collide.py --out figures/collision.gif

The view is cut through the middle, so the colour (von Mises stress) shows the pressure waves inside.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import warp as wp

from gpumpm import Elastic, MechanicalMPM
from gpumpm.scenes import spheres, stable_dt, whole_steps

TOP = 3e5            # Pa, darkest colour
STOPS = np.array([[0xcc, 0xe3, 0xfd], [0x6a, 0xab, 0xf1], [0x25, 0x7d, 0xe0], [0x0e, 0x3d, 0x7e]], float)


def von_mises(m, H):
    s = m.cauchy(H)
    dev = s - np.trace(s, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
    return np.sqrt(1.5 * (dev**2).sum(axis=(1, 2)))


def draw(x, value, top, domain, width, radius):
    """Orthographic point splat, far to near."""
    turn, tilt = np.radians(18), np.radians(24)
    x = x - np.asarray(domain) / 2
    a = np.cos(turn) * x[:, 0] + np.sin(turn) * x[:, 2]
    depth = -np.sin(turn) * x[:, 0] + np.cos(turn) * x[:, 2]
    b = np.cos(tilt) * x[:, 1] + np.sin(tilt) * depth
    near = np.cos(tilt) * depth - np.sin(tilt) * x[:, 1]
    scale = 0.94 * width / domain[0]
    height = int(0.60 * width)
    order = np.argsort(near)
    px, py = (width / 2 + scale * a[order]).astype(int), (height / 2 - scale * b[order]).astype(int)
    t = np.clip(value[order] / top, 0, 1) * (len(STOPS) - 1)
    i = np.minimum(t.astype(int), len(STOPS) - 2)
    rgb = STOPS[i] + (t - i)[:, None] * (STOPS[i + 1] - STOPS[i])
    image = np.full((height, width, 3), 255, np.uint8)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius + 1:
                image[np.clip(py + dy, 0, height - 1), np.clip(px + dx, 0, width - 1)] = rgb
    return image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", type=int, default=20, help="cells per ball radius")
    p.add_argument("--frames", type=int, default=70)
    p.add_argument("--width", type=int, default=760)
    p.add_argument("--device", default="cuda:0" if wp.is_cuda_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("figures/collision.gif"))
    a = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING

    radius, speed = 0.1, 4.0
    soft = Elastic(young=1e6, poisson=0.3, rho=1000.0)
    dx = radius / a.cells
    x, volume, side, domain = spheres(radius, 0.04, dx)
    v = np.zeros_like(x)
    v[:, 0] = speed * side
    dt, per_frame = whole_steps(0.045 / a.frames, stable_dt(soft, dx, speed, courant=0.25))
    m = MechanicalMPM(x, volume, v, soft, dx, dt, domain, a.device, precision="fp32", sort_every=200)
    first, images, keep = m.balance(), [], x[:, 2] <= domain[2] / 2 + 1e-9
    font = ImageFont.load_default(size=16)
    spent, peak = 0.0, 0.0
    for frame in range(a.frames + 1):
        state = m.state()
        stress = von_mises(m, state[3])
        peak = max(peak, float(np.quantile(stress, 0.999)))
        picture = Image.fromarray(draw(state[0][keep], stress[keep], TOP, domain, a.width, max(1, round(0.3 * a.width / domain[0] * dx))))
        pen = ImageDraw.Draw(picture)
        pen.text((14, 12), f"{m.n:,} particles, t = {1e3 * m.time:4.1f} ms", fill=(25, 25, 25), font=font)
        pen.text((14, 34), f"von Mises stress, light 0 to dark {TOP / 1e3:.0f} kPa and above", fill=(102, 102, 102), font=font)
        images.append(picture.quantize(64, dither=Image.Dither.NONE))
        if frame < a.frames:
            t = time.perf_counter()
            m.advance(per_frame, graph=m.device.is_cuda)
            wp.synchronize_device(m.device)
            spent += time.perf_counter() - t
    last = m.balance()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(a.out, save_all=True, append_images=images[1:], duration=60, loop=0, optimize=True)
    scale = m.material.rho * volume * m.n * speed
    report = dict(particles=m.n, steps=m.step_count, solver_seconds=round(spent, 2),
                  momentum_change=float(np.abs(last["momentum"] - first["momentum"]).max() / scale),
                  angular_change=float(np.abs(last["angular"] - first["angular"]).max() / (scale * radius)),
                  energy_kept=float((last["kinetic"] + last["elastic"]) / (first["kinetic"] + first["elastic"])),
                  stress_999=peak)
    print(json.dumps(report, indent=1))
    print(f"{a.out}  {a.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
