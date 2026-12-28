"""Time the Johnson-Cook solver on CPU and GPU from the same instant of the Taylor test.

    python benchmarks/metal_profile.py --devices cuda:0 cpu --threads 1 6 12 --out results/metal

The bar is computed once per call to 20 microseconds, in FP64 on the first device, when its foot is
flowing. Every run of that call then starts from that state. A batch is the same STEPS steps on every device, and the state is restored and sorted before
each batch, so all devices do the same plastic work. "no_yield" repeats the run with an unreachable
yield stress: the difference is the price of plasticity. These times contain no sorting. "ms_run" is the
time per step of one longer run of RUN steps from the same state, with all the sorting that the solver
does by itself on CPU threads, and after steps 200 and 400 on a GPU. "run_sorts" counts them.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
import warp as wp

from gpumpm import COPPER, ThermoMechanicalMPM
from gpumpm.scenes import quarter_cylinder, stable_dt
from taylor import L0, R0, SPEED

STEPS, BATCHES, RUN = 20, 5, 400
LAWS = {"jc": COPPER, "no_yield": replace(COPPER, a=1e13)}


def build(cells, metal, **options):
    dx = R0 / cells
    x, volume, _, _ = quarter_cylinder(R0, L0, dx / 2)
    pad, wide = 3 * dx, np.ceil(2.4 * cells) * dx
    domain = [np.ceil(L0 / dx) * dx + 2 * pad, wide + 2 * pad, wide + 2 * pad]
    return ThermoMechanicalMPM(x + pad, volume, [-SPEED, 0, 0], metal, dx, stable_dt(metal, dx, SPEED), domain,
                    mirrors=[(d, pad, 1) for d in range(3)], **options)


def save(m):
    """Particle data in input order."""
    back = np.argsort(m.origin.numpy())
    return {name: getattr(m, name).numpy()[back] for name in m.names if name != "origin"}


def load(m, start):
    order = m.origin.numpy()
    for name, values in start.items():
        a = getattr(m, name)
        a.assign(values[order].astype(a.numpy().dtype))
    m.step_count = 0            # sorts every so many steps are counted from here
    m.sort()


def newton_iterations(metal, old, d, T, dt, eps, tol):
    """Iterations of the solver's Newton loop, repeated here for particles that yielded by `d`."""
    soft = 1 - np.clip((T - metal.T_ref) / (metal.T_melt - metal.T_ref), 0, 1)**metal.m
    shear = 3 * metal.lame[1]

    def flow(d):
        power, fast = metal.b * (old + d)**metal.n, 1 + metal.c * np.log(np.maximum(d / dt / metal.rate0, 1))
        slope = metal.n * power / (old + d) * fast
        return (metal.a + power) * fast * soft, (slope + (metal.a + power) * metal.c / d) * soft
    size = flow(d)[0] + shear * d
    low, high = np.zeros_like(d), (size - (metal.a + metal.b * old**metal.n) * soft) / shear
    guess, count, active = high.copy(), np.zeros(len(d), int), np.ones(len(d), bool)
    for _ in range(50):
        stress, slope = flow(guess)
        gap = size - shear * guess - stress
        count += active
        active &= np.abs(gap) > 8 * eps * size
        low, high = np.where(gap > 0, guess, low), np.where(gap > 0, high, guess)
        new = guess + gap / (shear + slope)
        new = np.where((new < low) | (new > high), (low + high) / 2, new)
        done = np.abs(new - guess) <= tol * new
        guess = np.where(active, new, guess)
        active &= ~done
        if not active.any():
            break
    return count


def activity(cells, start, device, threads):
    """Share of particles that yield in one step, and their Newton iterations."""
    m = build(cells, COPPER, device=device, precision="fp64", threads=threads)
    load(m, start)
    m.advance(1)
    after = save(m)
    start, after = start["history"], after["history"]
    d = after["ep"] - start["ep"]
    on = (d > 0) & (start["ep"] > 0)
    for name, eps, tol in (("fp64", 2.2e-16, 1e-8), ("fp32", 1.2e-7, 1e-4)):
        n = newton_iterations(COPPER, start["ep"][on], d[on], start["theta"][on] + COPPER.T_ref, m.dt, eps, tol)
        print(f"{name}: {100 * np.mean(d > 0):.1f} % of {len(d)} particles yield in this step, "
              f"{n.mean():.1f} Newton iterations on average, 99 % need {int(np.percentile(n, 99))} or fewer", flush=True)
    print(f"plastic strain up to {start['ep'].max():.2f}, "
          f"{100 * np.mean(start['ep'] > 0):.1f} % of the particles have yielded before")


def measure(m, start, whole):
    def clock(work):
        wp.synchronize_device(m.device)
        t = time.perf_counter()
        work()
        wp.synchronize_device(m.device)
        return 1e3 * (time.perf_counter() - t)

    def batch(steps=STEPS):
        load(m, start)
        sorts = m.sort_count
        ms = clock(lambda: m.advance(steps, graph=m.device.is_cuda)) / steps
        return ms, m.sort_count - sorts
    batch()                                                     # compile, record, bring the clock up
    before = start["history"]["ep"].mean()
    times, sorts = zip(*[batch() for _ in range(BATCHES)])
    if any(sorts):
        raise RuntimeError("A sort fell inside a timed batch")
    gained = (m.history.numpy()["ep"].astype(np.float64).mean() - before) / STEPS
    sort_ms = clock(m.sort)
    run_ms, run_sorts = "", ""
    if whole:
        m.sort_every = 200 if m.device.is_cuda else 0
        run_ms, run_sorts = batch(RUN)
    return times, sort_ms, gained, run_ms, run_sorts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", type=int, nargs="+", default=[32], help="cells across the radius")
    p.add_argument("--devices", nargs="+", default=["cuda:0", "cpu"], help="the first also computes the start")
    p.add_argument("--precision", nargs="+", default=["fp64", "fp32"])
    p.add_argument("--threads", type=int, nargs="+", default=[1], help="CPU threads")
    p.add_argument("--time", type=float, default=20e-6, help="instant of the Taylor test, s")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    a.out.mkdir(parents=True, exist_ok=True)
    rows, first = [], a.devices[0]
    most = max(a.threads) if first == "cpu" else 1
    for cells in a.cells:
        m = build(cells, COPPER, device=first, precision="fp64", sort_every=200, threads=most)
        m.advance(round(a.time / m.dt), graph=m.device.is_cuda)
        start = save(m)
        del m
        activity(cells, start, first, most)
        cases = [(d, q, law, n) for d in a.devices for q in a.precision for law in LAWS
                 for n in (a.threads if d == "cpu" else [1])]
        for device, precision, law, threads in cases:
            m = build(cells, LAWS[law], device=device, precision=precision, threads=threads)
            times, sort_ms, gained, run_ms, run_sorts = measure(
                m, start, whole=law == "jc" and (m.device.is_cuda or threads == max(a.threads)))
            rows.append(dict(device=device.split(":")[0], precision=precision, law=law, threads=threads, particles=m.n,
                             ms_median=round(float(np.median(times)), 4), ms_min=round(min(times), 4),
                             ms_max=round(max(times), 4), sort_ms=round(sort_ms, 2),
                             plastic_strain_per_step=float(f"{gained:.4g}"),
                             ms_run=run_ms and round(run_ms, 4), run_sorts=run_sorts,
                             first_step=round(a.time / m.dt) + 1, steps=STEPS,
                             ms_batches=" ".join(f"{t:.4f}" for t in times)))
            print(*rows[-1].values(), flush=True)
            del m
    with open(a.out / "profile.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
