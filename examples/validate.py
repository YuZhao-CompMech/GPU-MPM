"""Run the validation cases and store raw data plus a summary.

    python examples/validate.py --device cuda:0 --out results/validation

slab     copper, 50 mm, 293.15 K, one face jumps to 500 K; series solution
plate    copper, 20 mm square, uniform 1e9 W/m^3, edges at 293.15 K; double series, steady state
bar      3-D steel bar (nu = 0), first quarter moving at 10 m/s; D'Alembert solution
wave     same bar in its first free-free mode; error in FP64, FP32 and FP32 with textbook variables
yield    copper plate hits a wall at 20 m/s, linear hardening; elastic and plastic plane waves
moving   temperature mode in a block that rests, flies diagonally or spins; exponential decay
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import warp as wp

from gpumpm import Conductor, JohnsonCook, MechanicalMPM, ThermalMPM, ThermoMechanicalMPM
from gpumpm.analytic import bar_mode, heated_square, plastic_impact, slab, struck_bar
from gpumpm.scenes import STEEL, bar, box, stable_dt, whole_steps
from gpumpm.thermal import longest_step

COPPER = Conductor(rho=8960.0, heat_capacity=385.0, conductivity=400.0)


def conductor(cells, dx, time, device, held, start, **options):
    """A copper block of cells[0] x cells[1] x cells[2], run to `time`. Its faces are insulated, except those in `held`:
    {(axis, side): temperature}. Returns the solver and the particle positions from the corner of the block."""
    low, size = 2 * dx, np.array(cells) * dx
    x, volume = box([low] * 3, low + size, dx)
    walls = [(d, low if side == 1 else low + size[d], side, held.get((d, side))) for d in range(3) for side in (1, -1)]
    dt, steps = whole_steps(time, longest_step(COPPER, dx))
    m = ThermalMPM(x, volume, COPPER, dx, dt, size + 2 * low, start, walls=walls, device=device, **options)
    m.advance(steps)
    return m, x - low


def run_slab(device, out, cells=(25, 50, 100), times=(0.1, 0.5, 2.0)):
    length, start, wall = 0.05, 293.15, 500.0
    rows, keep = [], {}
    for n in cells:
        for t in times:
            m, x = conductor((n, 3, 3), length / n, t, device, {(0, 1): wall}, start, before=start)
            T = m.temperature()
            err = T - slab(x[:, 0], t, length, COPPER.diffusivity, start, wall)
            rows.append(dict(cells=n, time=t, rms=float(np.sqrt(np.mean(err**2))), max=float(abs(err).max())))
            if n == cells[1]:
                line = (x[:, 1:] == x[0, 1:]).all(axis=1)
                keep.update({"x": x[line, 0], f"T_{t}": T[line]})
    np.savez(out / "slab.npz", times=times, diffusivity=COPPER.diffusivity, **keep)
    return rows


def run_plate(device, out, cells=(10, 20, 40, 80)):
    side, wall, q = 0.02, 293.15, 1e9
    slowest = COPPER.diffusivity * 2 * (np.pi / side)**2          # decay rate of the slowest mode
    rows = []
    for n in cells:
        edges = {(d, s): wall for d in (0, 1) for s in (1, -1)}
        m, _ = conductor((n, n, 3), side / n, 18 / slowest, device, edges, wall, source=q)      # exp(-18) = 1.5e-8
        T = m.nodal()[2:3 + n, 2:3 + n, 3]
        line = side / n * np.arange(n + 1)
        exact = heated_square(*np.meshgrid(line, line, indexing="ij"), side, q, COPPER.conductivity, wall)
        rows.append(dict(cells=n, steps=m.step_count, centre=float(T[n // 2, n // 2]),
                         centre_exact=float(exact[n // 2, n // 2]), max_error=float(abs(T - exact).max())))
    np.savez(out / "plate.npz", T=T, exact=exact, line=line)
    return rows


def run_bar(device, out, cells=(64, 128, 256)):
    length, striker, v0, gauge = 0.4, 0.1, 10.0, 0.25
    speed = STEEL.bar_speed
    plateau = 0.5 * STEEL.rho * speed * v0
    snapshots = np.array([0.02, 0.04, 0.056]) * 1e-3
    end, rows = 0.075e-3, []
    for precision, n in [("fp64", n) for n in cells] + [("fp32", cells[-1])]:
        dx = length / n
        x, volume, X, domain = bar(length, 4 * dx, dx)
        v = np.zeros_like(x)
        v[:, 0] = np.where(X < striker, v0, 0.0)
        dt, steps = whole_steps(end, 0.3 * dx / speed)
        m = MechanicalMPM(x, volume, v, STEEL, dx, dt, domain, device, precision)
        at_gauge = np.abs(X - gauge) < 0.51 * dx
        start = m.balance()
        every, clock, stress, profile = max(1, steps // 600), [], [], {}
        marks = {int(round(t / dt)): t for t in snapshots}
        while m.step_count < steps:
            stop = min([steps, m.step_count + every - m.step_count % every]
                       + [s for s in marks if s > m.step_count])
            m.advance(stop - m.step_count)
            _, _, _, H = m.state()
            clock.append(m.time)
            stress.append(m.cauchy(H[at_gauge])[:, 0, 0].mean())
            if stop in marks and n == cells[-1] and precision == "fp64":
                sxx = m.cauchy(H)[:, 0, 0]
                section = np.unique(np.round(X, 9))
                profile[f"s_{marks[stop]:.6f}"] = np.array([sxx[np.abs(X - a) < 1e-8].mean() for a in section])
                profile["X"] = section
        clock, stress = np.array(clock), np.array(stress)
        exact = STEEL.young * struck_bar(np.array(gauge), clock, length, striker, speed, v0)[1]
        # The pulse occupies [t0, t0 + 2 Ls / c]. Judge the middle half, away from both fronts.
        t0, width = (gauge - striker) / speed, 2 * striker / speed
        middle = (clock > t0 + 0.25 * width) & (clock < t0 + 0.75 * width) & (exact < 0)
        level = -stress[middle].mean()
        half = clock[np.argmax(-stress > 0.5 * plateau)]
        finish = m.balance()
        rows.append(dict(precision=precision, cells=n, particles=m.n, steps=steps, plateau_MPa=level / 1e6, theory_MPa=plateau / 1e6,
                         plateau_error=float(level / plateau - 1), arrival_us=float(half * 1e6),
                         arrival_theory_us=float(t0 * 1e6), l1_error=float(np.mean(abs(stress - exact)) / plateau),
                         momentum_drift=float(abs(finish["momentum"][0] / start["momentum"][0] - 1)),
                         energy_kept=float((finish["kinetic"] + finish["elastic"]) / (start["kinetic"] + start["elastic"]))))
        if n == cells[-1] and precision == "fp64":
            np.savez(out / "bar.npz", clock=clock, stress=stress, exact=exact, plateau=plateau,
                     snapshots=snapshots, **profile)
    return rows


def run_wave(device, out, cells=(16, 32, 64, 128), length=0.4, v0=0.1, periods=0.75):
    """Peak strain is about 2e-5 and peak displacement about 3 micrometres."""
    rows = []
    for n in cells:
        dx = length / n
        x, volume, X, domain = bar(length, 4 * dx, dx)
        v = np.zeros_like(x)
        v[:, 0] = bar_mode(X, 0.0, length, STEEL.bar_speed, v0)[1]
        dt, steps = whole_steps(periods * 2 * length / STEEL.bar_speed, stable_dt(STEEL, dx))
        row = dict(cells=n, particles=len(x), steps=steps)
        for name, options in (("fp64", {}), ("fp32", dict(precision="fp32")),
                              ("fp32_textbook", dict(precision="fp32", form="F"))):
            m = MechanicalMPM(x, volume, v, STEEL, dx, dt, domain, device, **options)
            m.advance(steps)
            exact = bar_mode(X, m.time, length, STEEL.bar_speed, v0)[0]
            row[name] = float(np.sqrt(np.sum((m.state()[0][:, 0] - x[:, 0] - exact)**2) / np.sum(exact**2)))
        rows.append(row)
    return rows


def run_yield(device, out, cells=(100, 200, 400), length=0.05, speed=20.0):
    metal = JohnsonCook(young=117e9, poisson=0.35, rho=8930.0, a=157e6, b=425e6)
    exact, rows = plastic_impact(metal, speed), []
    fast, slow = exact["elastic_speed"], exact["plastic_speed"]
    for precision, n in [("fp64", n) for n in cells] + [("fp32", cells[-1])]:
        dx = length / n
        x, volume, X, domain = bar(length, 3 * dx, dx)
        low, high = 3 * dx, 6 * dx                      # mirrors on all long sides give uniaxial strain
        walls = [(0, low, 1), (1, low, 1), (1, high, -1), (2, low, 1), (2, high, -1)]
        dt, steps = whole_steps(0.6 * length / fast, stable_dt(metal, dx))
        m = ThermoMechanicalMPM(x, volume, [-speed, 0, 0], metal, dx, dt, domain, device=device, precision=precision, mirrors=walls)
        start = m.balance()
        m.advance(steps)
        s = m.state()
        b = m.balance(s)
        stress = -m.cauchy(*s[3:])[:, 0, 0]
        ray, gap = X / m.time, fast - slow
        plateau = stress[(ray > 0.2 * slow) & (ray < 0.7 * slow)].mean()
        ahead = stress[(ray > slow + 0.35 * gap) & (ray < fast - 0.35 * gap)].mean()
        front = X[stress > 0.5 * (exact["elastic_limit"] + exact["plateau"])].max() / m.time
        rows.append(dict(precision=precision, cells=n, particles=m.n, steps=steps, plateau_MPa=plateau / 1e6,
                         plateau_theory=exact["plateau"] / 1e6, limit_MPa=ahead / 1e6,
                         limit_theory=exact["elastic_limit"] / 1e6, front=front, front_theory=slow,
                         energy_kept=(b["kinetic"] + b["elastic"] + b["heat"] / metal.work_to_heat) / start["kinetic"]))
        if n == cells[-1] and precision == "fp64":
            section = np.unique(np.round(X, 9))
            np.savez(out / "yield.npz", X=section, time=m.time, **exact,
                     stress=np.array([stress[np.abs(X - a) < 1e-8].mean() for a in section]))
    return [{k: float(v) if isinstance(v, np.floating) else v for k, v in r.items()} for r in rows]


def run_moving(device, out, cells=(8, 16, 32, 64), time=0.5):
    """A very soft block, so that sound does not force tiny steps at this conduction speed."""
    metal = JohnsonCook(young=1e4, poisson=0.0, rho=1000.0, a=1e9, heat_capacity=1.0, conductivity=20.0)
    k, rows = np.pi, []
    for n in cells:
        dx, row = 1.0 / n, dict(cells=n)
        for name, speed, spin in (("rest", 0.0, 0.0), ("flight", 1.0, 0.0), ("spin", 0.0, 0.5)):
            x, volume = box([0.6, 0.6, 0.6], [1.6, 1.6 if spin else 0.6 + 4 * dx, 0.6 + 4 * dx], dx)
            v = speed * np.array([0.9, 0.4, 0.3]) + np.cross([0, 0, spin], x - x.mean(axis=0))
            initial = 300 + 10 * np.cos(k * (x[:, 0] - 0.6))
            dt, steps = whole_steps(time, min(0.1 * dx**2 / metal.diffusivity, stable_dt(metal, dx, 1.5)))
            m = ThermoMechanicalMPM(x, volume, v, metal, dx, dt, [2.4, 2.4, 1.6], temperature=initial, device=device)
            before = m.balance()["heat"]
            m.advance(steps)
            s = m.state()
            exact = 300 + (initial - 300) * np.exp(-metal.diffusivity * k**2 * time)
            row[name] = float(np.sqrt(np.mean((s[6] - exact)**2)))
            row[f"{name}_heat_change"] = float(m.balance(s)["heat"] / before - 1)
        rows.append(dict(row, steps=steps))
    return rows


MOTIONS = ("rest", "flight", "spin")
RUNS = {        # what identifies a row, and the rows that a complete case has
    "slab": (("cells", "time"), [(n, t) for n in (25, 50, 100) for t in (0.1, 0.5, 2.0)]),
    "plate": (("cells",), [(n,) for n in (10, 20, 40, 80)]),
    "bar": (("precision", "cells"), [("fp64", 64), ("fp64", 128), ("fp64", 256), ("fp32", 256)]),
    "wave": (("cells",), [(n,) for n in (16, 32, 64, 128)]),
    "yield": (("precision", "cells"), [("fp64", 100), ("fp64", 200), ("fp64", 400), ("fp32", 400)]),
    "moving": (("cells",), [(n,) for n in (8, 16, 32, 64)]),
}


def limits(name, r):
    """Acceptance checks of one row, a little above the errors of the published run."""
    n = r["cells"]
    off = lambda value, theory: abs(r[value] / r[theory] - 1)
    if name == "slab":
        rms, largest = {25: (2.5, 11), 50: (0.45, 1.5), 100: (0.11, 0.32)}[n]
        return {"rms": r["rms"] < rms, "max": r["max"] < largest}
    if name == "plate":
        limit = 0.03 * (80 / n)**2                  # second order
        return {"max_error": r["max_error"] < limit, "centre": abs(r["centre"] - r["centre_exact"]) < limit}
    if name == "bar":
        plateau, l1, arrival, energy = {64: (0.01, 0.08, 0.05, 0.95), 128: (1e-3, 0.055, 0.03, 0.97),
                                        256: (1e-3, 0.04, 0.02, 0.98)}[n]
        return {"plateau": abs(r["plateau_error"]) < plateau and off("plateau_MPa", "theory_MPa") < plateau,
                "l1_error": r["l1_error"] < l1, "arrival": off("arrival_us", "arrival_theory_us") < arrival,
                "momentum": r["momentum_drift"] < {"fp64": 1e-11, "fp32": 1e-4}[r["precision"]],
                "energy": energy < r["energy_kept"] < 1.001}
    if name == "wave":
        return {"fp64": r["fp64"] < {16: 8e-3, 32: 2e-3, 64: 5e-4, 128: 1e-4}[n], "fp32": r["fp32"] < 1.1 * r["fp64"],
                "fp32_textbook": r["fp32_textbook"] > 2 * r["fp32"]}
    if name == "yield":
        plateau, limit, front, energy = {100: (5e-3, 0.05, 0.03, 0.99), 200: (3e-3, 0.04, 0.015, 0.995),
                                         400: (3e-3, 0.03, 0.01, 0.997)}[n]
        return {"plateau": off("plateau_MPa", "plateau_theory") < plateau, "limit": off("limit_MPa", "limit_theory") < limit,
                "front": off("front", "front_theory") < front, "energy": energy < r["energy_kept"] < 1.001}
    if name == "moving":
        return {**{k: r[k] < {8: 0.06, 16: 0.02, 32: 6e-3, 64: 3e-3}[n] for k in MOTIONS},
                **{f"{k}_heat": abs(r[f"{k}_heat_change"]) < 1e-11 for k in MOTIONS}}


def problems(name, rows):
    """What is wrong with the rows of a case: runs that are missing, numbers that are not finite, limits exceeded.

    Every row is checked against the limits of its own grid and precision, in any order.
    """
    fields, expected = RUNS[name]
    found = [tuple(r[f] for f in fields) for r in rows]
    if sorted(found) != sorted(expected):
        return [f"{name}: expected the runs {sorted(expected)}, found {sorted(found)}"]
    bad = []
    for key, r in zip(found, rows):
        broken = [k for k, v in r.items() if not isinstance(v, str) and not np.isfinite(v)]
        bad += [f"{name} {key}: {k}" for k in broken or [k for k, good in limits(name, r).items() if not good]]
    if name == "plate" and not bad:
        errors = [r["max_error"] for r in sorted(rows, key=lambda r: r["cells"])]
        if not all(coarse > 3.5 * fine for coarse, fine in zip(errors, errors[1:])):
            bad.append("plate: order of convergence")
    return bad


CASES = {"slab": run_slab, "plate": run_plate, "bar": run_bar, "wave": run_wave, "yield": run_yield, "moving": run_moving}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0" if wp.is_cuda_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("results/validation"))
    p.add_argument("--only", choices=list(CASES))
    a = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    a.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, fn in CASES.items():
        if a.only in (None, name):
            t = time.perf_counter()
            rows = fn(a.device, a.out)
            print(f"{name}  ({time.perf_counter() - t:.1f} s on {a.device})")
            for r in rows:
                print("  ", {k: v if isinstance(v, str) else float(f"{v:.6g}") for k, v in r.items()}, flush=True)
            (a.out / f"{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
            failed += problems(name, rows)
    if failed:
        sys.exit("Outside the accepted limits: " + ", ".join(failed))
    print("All results are within the accepted limits")


if __name__ == "__main__":
    main()
