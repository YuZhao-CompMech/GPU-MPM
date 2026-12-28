"""Physics checks for plasticity, plastic heating, conduction on moving particles and mirrors."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import warp as wp

from gpumpm.analytic import plastic_impact
from gpumpm.materials import COPPER, Elastic, JohnsonCook, material_point
from gpumpm.mechanical import MechanicalMPM
from gpumpm.scenes import bar, box, quarter_cylinder, stable_dt
from gpumpm.thermomechanical import ThermoMechanicalMPM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import taylor

wp.config.log_level = wp.LOG_WARNING
CUDA = wp.is_cuda_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA else [])
LINEAR = JohnsonCook(young=117e9, poisson=0.35, rho=8930.0, a=157e6, b=425e6)
STILL = replace(COPPER, expansion=0.0, conductivity=0.0)


def point(material, L, time, steps, precision="fp64"):
    """Mises stress, mean stress, plastic strain and heating under a constant velocity gradient."""
    s, h = material_point(material, L, time, steps, precision)
    dev = s - np.trace(s) / 3 * np.eye(3)
    return np.sqrt(1.5 * (dev**2).sum()), np.trace(s) / 3, float(h["ep"]), float(h["theta"])


def shear_reference(metal, rate, time, steps=20000):
    """Adiabatic simple shear by bisection on plain floats, small elastic strain."""
    stiff, dt = 3 * metal.lame[1], time / steps
    stress, ep, T = 0.0, 0.0, metal.T_ref
    for _ in range(steps):
        trial = stress + stiff * rate / np.sqrt(3) * dt
        low, high = 0.0, trial / stiff
        if trial <= float(metal.flow_stress(ep, 0.0, T)):
            high = 0.0
        for _ in range(45 if high else 0):
            d = 0.5 * (low + high)
            if trial - stiff * d > float(metal.flow_stress(ep + d, d / dt, T)):
                low = d
            else:
                high = d
        stress, ep = trial - stiff * high, ep + high
        T += metal.work_to_heat * stress * high / (metal.rho * metal.heat_capacity)
    return stress, ep, T - metal.T_ref


class MaterialTests(unittest.TestCase):
    def test_johnson_cook_shear_matches_reference(self):
        L = np.zeros((3, 3))
        L[0, 1] = 1e4
        exact = shear_reference(STILL, 1e4, 1e-4, 4000)
        for precision in ("fp64", "fp32"):
            with self.subTest(precision=precision):
                stress, mean, ep, heating = point(STILL, L, 1e-4, 4000, precision)
                np.testing.assert_allclose([stress, ep, heating], exact, rtol=1e-3)
                self.assertLess(abs(mean), 1e-3 * stress)

    def test_stress_stays_on_the_hardening_line(self):
        """Catches a return mapping that stops before it reaches the yield surface."""
        L = np.zeros((3, 3))
        L[0, 1], L[1, 2] = 1e4, -4e3
        for precision, rtol in (("fp64", 1e-10), ("fp32", 1e-5)):
            for steps in (100, 3000):
                with self.subTest(precision=precision, steps=steps):
                    stress, _, ep, _ = point(LINEAR, L, 1e-4, steps, precision)
                    self.assertGreater(ep, 0.5)
                    np.testing.assert_allclose(stress, 157e6 + 425e6 * ep, rtol=rtol)

    def test_elastic_slope_and_first_yield(self):
        rate, shear = 1e3, LINEAR.lame[1]
        L = np.zeros((3, 3))
        L[0, 1] = rate
        time = 0.9 * LINEAR.a / (np.sqrt(3) * shear * rate)             # 90 % of the way to yield
        stress, _, ep, _ = point(LINEAR, L, time, 100)
        self.assertEqual(ep, 0.0)
        np.testing.assert_allclose(stress, 0.9 * LINEAR.a, rtol=1e-4)
        self.assertGreater(point(LINEAR, L, 1.3 * time, 100)[2], 0.0)

    def test_guards(self):
        with self.assertRaises(ValueError):
            replace(COPPER, a=0.0)
        with self.assertRaises(ValueError):
            replace(COPPER, T_melt=200.0)
        x, vol = box([0.3] * 3, [0.5] * 3, 0.1)
        hot = replace(COPPER, conductivity=1e9)
        with self.assertRaises(ValueError):
            ThermoMechanicalMPM(x, vol, 0.0, hot, 0.1, stable_dt(hot, 0.1), [1.0] * 3, device="cpu")

    def test_impact_reference_needs_yielding(self):
        yield_speed = LINEAR.wave_speed * LINEAR.a / (2 * LINEAR.lame[1])
        for speed in (-1.0, 0.0, 0.99 * yield_speed):
            with self.assertRaises(ValueError):
                plastic_impact(LINEAR, speed)
        r = plastic_impact(LINEAR, yield_speed)
        np.testing.assert_allclose(r["plateau"], r["elastic_limit"], rtol=1e-12)


class TaylorTests(unittest.TestCase):
    def test_diameters_are_read_at_the_right_height(self):
        x, _, ring, layer = quarter_cylinder(taylor.R0, taylor.L0, taylor.R0 / 16)
        want = dict(L=25.4, D=7.6, W=7.6)
        for k, v in taylor.measure(x, ring, layer).items():
            np.testing.assert_allclose(v, want[k], rtol=1e-12)
        bulged = x.copy()
        bulged[layer == layer.max() // 2, 1:] *= 1.5                    # a belly well above the wall
        np.testing.assert_allclose(taylor.measure(bulged, ring, layer)["D"], 7.6, rtol=1e-12)
        folded = x.copy()
        folded[layer == 5, 0] = 0.0
        for wrong in (folded, x * [0.1, 1, 1]):                         # not monotonic, shorter than 0.2 L0
            with self.assertRaises(ArithmeticError):
                taylor.measure(wrong, ring, layer)

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_taylor_lengths_match_the_published_run(self):
        for case in ("linear", "jc"):
            stored = json.loads((ROOT / "results" / "taylor" / f"{case}.json").read_text(encoding="utf8"))["rows"][0]
            row = taylor.run(taylor.CASES[case], stored["cells"], "cuda:0", "fp32")[0]
            for k in "LDW":
                with self.subTest(case=case, size=k):
                    np.testing.assert_allclose(row[k], stored[k], rtol=0, atol=2e-3)


class SolverTests(unittest.TestCase):
    def test_threads_never_share_a_node_when_hot_metal_starts_to_move(self):
        """At rest at first, so a sort planned from the starting speed alone would come far too late."""
        dx = 1e-3
        x, vol = box([5 * dx, 3 * dx, 3 * dx], [112 * dx, 6 * dx, 6 * dx], dx)
        x = x[abs(x[:, 0] - 58.5 * dx) > 2 * dx]
        walls = [(0, 5 * dx, 1), (0, 112 * dx, -1)] + [(d, a * dx, s) for d in (1, 2) for a, s in ((3, 1), (6, -1))]
        one, two = (ThermoMechanicalMPM(x, vol, 0.0, COPPER, dx, stable_dt(COPPER, dx), [117 * dx, 9 * dx, 9 * dx], temperature=1294.0,
                             device="cpu", threads=n, mirrors=walls) for n in (1, 2))
        stencil = np.stack(np.meshgrid(*[range(3)] * 3, indexing="ij"), -1).reshape(-1, 3)
        for _ in range(150):
            base = np.floor((two.X.numpy() + two.u.numpy()) / dx - 0.5).astype(int)
            for colour in two._scatter_shares:
                a, b = (np.unique((base[i:j, None] + stencil).reshape(-1, 3) @ [10**6, 1000, 1]) for i, j in colour)
                self.assertEqual(len(np.intersect1d(a, b)), 0)
            one.advance(1)
            two.advance(1)
        np.testing.assert_allclose(two.state()[1], one.state()[1], rtol=0, atol=1e-7)

    def test_elastic_and_plastic_waves(self):
        length, cells, speed = 0.05, 200, 20.0
        dx, exact = length / cells, plastic_impact(LINEAR, speed)
        x, vol, X, domain = bar(length, 3 * dx, dx)
        a, b = 3 * dx, 6 * dx
        m = ThermoMechanicalMPM(x, vol, [-speed, 0, 0], LINEAR, dx, stable_dt(LINEAR, dx), domain, device="cpu",
                     mirrors=[(0, a, 1), (1, a, 1), (1, b, -1), (2, a, 1), (2, b, -1)])
        start = m.balance()["kinetic"]
        m.advance(round(0.6 * length / exact["elastic_speed"] / m.dt))
        s = m.state()
        ray, stress = X / m.time, -m.cauchy(*s[3:])[:, 0, 0]
        slow = exact["plastic_speed"]
        np.testing.assert_allclose(stress[(ray > 0.2 * slow) & (ray < 0.7 * slow)].mean(), exact["plateau"], rtol=0.005)
        front = X[stress > 0.5 * (exact["plateau"] + exact["elastic_limit"])].max() / m.time
        np.testing.assert_allclose(front, slow, rtol=0.02)
        end = m.balance(s)
        np.testing.assert_allclose(end["kinetic"] + end["elastic"] + end["heat"] / LINEAR.work_to_heat, start, rtol=0.01)

    def test_quarter_model_equals_full_model(self):
        dx, speed = 0.5e-3, 150.0
        def solve(low, mirrors):
            x, vol = box([3 * dx, low, low], [11 * dx, 12 * dx, 12 * dx], dx)
            m = ThermoMechanicalMPM(x, vol, [-speed, 0, 0], COPPER, dx, stable_dt(COPPER, dx, speed), [16 * dx, 20 * dx, 20 * dx],
                         device="cpu", mirrors=[(0, 3 * dx, 1), *mirrors])
            m.advance(60)
            return x, m.state()
        X, full = solve(4 * dx, [])
        x, part = solve(8 * dx, [(1, 8 * dx, 1), (2, 8 * dx, 1)])
        kept = (X[:, 1] > 8 * dx) & (X[:, 2] > 8 * dx)
        np.testing.assert_allclose(X[kept], x, rtol=0, atol=1e-15)
        self.assertGreater(part[5].max(), 0.01)
        for a, b, size in zip(full, part, (dx, speed, speed / dx, 1e-2, 1e-2, 1e-2, 1.0)):
            np.testing.assert_allclose(a[kept], b, rtol=0, atol=1e-8 * size)      # Newton stops at 1e-8

    def test_conduction_follows_moving_particles(self):
        metal = JohnsonCook(young=1e4, poisson=0.0, rho=1000.0, a=1e9, heat_capacity=1.0, conductivity=20.0)
        def error(cells, velocity, spin):
            dx = 1 / cells
            x, vol = box([0.6] * 3, [1.6, 1.1, 0.6 + 4 * dx], dx)
            start = 300 + 10 * np.cos(np.pi * (x[:, 0] - 0.6))
            dt = min(0.1 * dx**2 / metal.diffusivity, stable_dt(metal, dx, 1.5))
            m = ThermoMechanicalMPM(x, vol, velocity + np.cross([0, 0, spin], x - x.mean(axis=0)), metal, dx, dt, [2.4, 2.4, 1.8],
                         temperature=start, device="cpu")
            heat = m.balance()["heat"]
            m.advance(round(0.3 / dt))
            s = m.state()
            np.testing.assert_allclose(m.balance(s)["heat"], heat, rtol=1e-12)
            exact = 300 + (start - 300) * np.exp(-metal.diffusivity * np.pi**2 * m.time)
            return np.sqrt(np.mean((s[6] - exact)**2))
        for velocity, spin in ((np.zeros(3), 0.0), (np.array([0.9, 0.4, 0.3]), 0.0), (np.zeros(3), 0.6)):
            with self.subTest(velocity=velocity, spin=spin):
                coarse, fine = error(8, velocity, spin), error(16, velocity, spin)
                self.assertLess(fine, 0.4 * coarse)
                self.assertLess(fine, 0.02)

    def test_the_trial_step_for_the_gradient_reports_nothing(self):
        """A particle that is about to leave must be reported by the first real step, with its own number."""
        metal = JohnsonCook(1.0, 0.0, 1.0, 1.0, conductivity=1e-5)
        for device in DEVICES:
            for precision in ("fp64", "fp32"):
                for every in (0, None):
                    with self.subTest(device=device, precision=precision, every=every):
                        m = ThermoMechanicalMPM([[4.0, 4.0, 4.0], [1.0, 4.0, 4.0]], 1.0, [[0.0] * 3, [-0.1, 0.0, 0.0]], metal, 1.0, 0.04,
                                     [10.0] * 3, device=device, precision=precision, sort_every=every)
                        with self.assertRaisesRegex(ArithmeticError, "^1 particle.*index 1,.*steps 0 and 1$"):
                            m.advance(1)

    def test_heated_block_between_walls(self):
        """No room to expand: sigma = -3 K alpha dT, no motion."""
        metal, dx = replace(COPPER, a=1e12), 1e-3
        x, vol = box([3 * dx] * 3, [7 * dx] * 3, dx)
        walls = [(d, at * dx, side) for d in range(3) for at, side in ((3, 1), (7, -1))]
        m = ThermoMechanicalMPM(x, vol, 0.0, metal, dx, stable_dt(metal, dx), [10 * dx] * 3, temperature=metal.T_ref + 50.0,
                     device="cpu", mirrors=walls)
        m.advance(50)
        s = m.state()
        want = -3 * metal.bulk * metal.expansion * 50.0 * np.eye(3)
        np.testing.assert_allclose(m.cauchy(*s[3:]), np.broadcast_to(want, (len(x), 3, 3)), rtol=0, atol=1e-6 * abs(want).max())

    def test_without_yield_it_matches_the_elastic_solver(self):
        metal, dx = replace(STILL, a=1e15), 1e-3
        x, vol, X, domain = bar(0.04, 4 * dx, dx)
        v = np.zeros_like(x)
        v[:, 0] = 0.5 * np.cos(np.pi * X / 0.04)
        dt = stable_dt(metal, dx)
        a = MechanicalMPM(x, vol, v, Elastic(metal.young, metal.poisson, metal.rho), dx, dt, domain, "cpu")
        b = ThermoMechanicalMPM(x, vol, v, metal, dx, dt, domain, device="cpu")
        a.advance(150)
        b.advance(150)
        sa, sb = a.state(), b.state()
        ua, ub = sa[0] - x, sb[0] - x
        self.assertLess(np.linalg.norm(ua - ub), 1e-3 * np.linalg.norm(ua))         # laws differ at second order
        self.assertEqual(sb[5].max(), 0.0)

    def test_devices_threads_and_sorting_agree(self):
        r, dx = 2e-3, 0.5e-3
        local, vol, _, _ = quarter_cylinder(r, 4e-3, dx / 2)
        np.testing.assert_allclose(vol.sum(), np.pi / 4 * r**2 * 4e-3, rtol=1e-12)
        x, speed = local + 3 * dx, 150.0
        def solve(**options):
            graph = options.pop("graph", False)
            m = ThermoMechanicalMPM(x, vol, [-speed, 0, 0], COPPER, dx, stable_dt(COPPER, dx, speed), [15 * dx, 14 * dx, 14 * dx],
                         mirrors=[(d, 3 * dx, 1) for d in range(3)], **options)
            m.advance(80, graph=graph)
            return m.state()
        first = solve(device="cpu")
        runs = [dict(device="cpu", threads=3), dict(device="cpu", sort_every=20)]
        if CUDA:
            runs += [dict(device="cuda:0"), dict(device="cuda:0", graph=True, sort_every=30)]
        for options in runs:
            with self.subTest(**options):
                for a, b, size in zip(first, solve(**options), (dx, speed, speed / dx, 1e-2, 1e-2, 1e-2, 1.0)):
                    np.testing.assert_allclose(a, b, rtol=0, atol=1e-7 * size)
        for a, b, size in zip(first, solve(device=DEVICES[-1], precision="fp32"), (dx, speed, speed / dx, 1e-2, 1e-2, 1e-1, 100.0)):
            np.testing.assert_allclose(a, b, rtol=0, atol=5e-3 * size)


if __name__ == "__main__":
    unittest.main()
