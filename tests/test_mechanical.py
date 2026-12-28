"""Physics checks for the mechanical solver, with elastic materials."""
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import warp as wp

from gpumpm.analytic import bar_mode
from gpumpm.materials import COPPER, Elastic, Law, Material, numbers
from gpumpm.mechanical import MechanicalMPM
from gpumpm.scenes import STEEL, bar, box, stable_dt, whole_steps
from gpumpm.team import LIBRARY
from gpumpm.thermomechanical import ThermoMechanicalMPM

wp.config.log_level = wp.LOG_WARNING
CUDA = wp.is_cuda_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA else [])
RUBBER = Elastic(young=1e6, poisson=0.3, rho=1000.0)


def standing_wave(cells, device="cpu", periods=0.75, v0=0.1, **options):
    """Relative L2 displacement error of the first free-free mode."""
    length = 0.4
    dx = length / cells
    x, vol, X, domain = bar(length, 2 * dx, dx)
    v = np.zeros_like(x)
    v[:, 0] = bar_mode(X, 0.0, length, STEEL.bar_speed, v0)[1]
    dt, steps = whole_steps(periods * 2 * length / STEEL.bar_speed, stable_dt(STEEL, dx))
    m = MechanicalMPM(x, vol, v, STEEL, dx, dt, domain, device, **options)
    m.advance(steps)
    u = m.state()[0][:, 0] - x[:, 0]
    exact = bar_mode(X, m.time, length, STEEL.bar_speed, v0)[0]
    return np.linalg.norm(u - exact) / np.linalg.norm(exact)


def shared_nodes(m):
    """Grid nodes that two threads of one colour would write in the next step."""
    base = np.floor((m.X.numpy() + m.u.numpy()) / m.dx - 0.5).astype(int)
    stencil = np.stack(np.meshgrid(*[range(3)] * 3, indexing="ij"), -1).reshape(-1, 3)
    shared = 0
    for colour in m._scatter_shares:
        nodes = [np.unique((base[a:b, None] + stencil).reshape(-1, 3) @ [10**8, 10**4, 1]) for a, b in colour]
        shared += len(np.concatenate(nodes)) - len(np.unique(np.concatenate(nodes)))
    return shared


@lru_cache(maxsize=None)
def hooke_law(precision):
    """The smallest useful law, and a pattern for new ones: Hooke's law with the strain as history."""
    n = numbers(precision)
    real, mat33 = n.real, n.mat33

    @wp.struct
    class HookeParams:
        rho: real
        lam: real
        mu: real

    @wp.struct
    class HookeHistory:
        strain: mat33

    @wp.func
    def hooke_stress(q: HookeParams, h: HookeHistory):
        return real(2.0) * q.mu * h.strain + q.lam * wp.trace(h.strain) * wp.identity(3, dtype=real)

    @wp.func
    def hooke_update(q: HookeParams, L: mat33, h: HookeHistory, dt: real):
        new = HookeHistory()
        new.strain = h.strain + real(0.5) * dt * (L + wp.transpose(L))
        return new

    return Law(HookeParams, HookeHistory, hooke_stress, hooke_update)


class Hooke(Material):
    @staticmethod
    def law(precision, form="H"):
        return hooke_law(precision)

    def constants(self):
        return dict(rho=self.rho, lam=self.lame[0], mu=self.lame[1])

    def jacobian(self, strain):
        return 1 + np.trace(strain, axis1=1, axis2=2)

    def cauchy(self, strain):
        lam, mu = self.lame
        return 2 * mu * strain + lam * np.trace(strain, axis1=1, axis2=2)[:, None, None] * np.eye(3)

    def energy(self, strain):
        return 0.5 * (self.cauchy(strain) * strain).sum(axis=(1, 2))


class SolidTests(unittest.TestCase):
    def test_a_new_material_needs_no_change_in_the_solver(self):
        dx = 1e-3
        x, vol, X, domain = bar(0.04, 4 * dx, dx)
        v = np.zeros_like(x)
        v[:, 0] = 0.5 * np.cos(np.pi * X / 0.04)
        constants = dict(young=200e9, poisson=0.3, rho=7850.0)
        for device in DEVICES:
            for precision in ("fp64", "fp32"):
                with self.subTest(device=device, precision=precision):
                    ends = []
                    for material in (Elastic(**constants), Hooke(**constants)):
                        m = MechanicalMPM(x, vol, v, material, dx, stable_dt(material, dx), domain, device, precision)
                        start = m.balance()["kinetic"]
                        m.advance(150)
                        s = m.state()
                        b = m.balance(s)
                        np.testing.assert_allclose(b["kinetic"] + b["elastic"], start, rtol=0.01)
                        ends.append((s[0] - x, m.cauchy(s[3])))
                    for a, b in zip(*ends):                         # strains are near 1e-4, so the laws agree
                        self.assertLess(np.linalg.norm(a - b), 2e-3 * np.linalg.norm(a))

    def test_materials_go_to_their_solver(self):
        args = [[0.5] * 3], 1e-3, 0.0
        with self.assertRaisesRegex(ValueError, "JohnsonCook needs ThermoMechanicalMPM"):
            MechanicalMPM(*args, COPPER, 0.1, 1e-6, [1.0] * 3, "cpu")
        with self.assertRaisesRegex(ValueError, "Elastic has no temperature"):
            ThermoMechanicalMPM(*args, STEEL, 0.1, 1e-6, [1.0] * 3, device="cpu")
        with self.assertRaisesRegex(ValueError, "no form"):
            ThermoMechanicalMPM(*args, COPPER, 0.1, 1e-6, [1.0] * 3, device="cpu", form="F")

    def test_guards(self):
        x, vol = box([0.3] * 3, [0.5] * 3, 0.1)
        with self.assertRaises(ValueError):
            MechanicalMPM(x, vol, 0.0, RUBBER, 0.1, 1.0, [1.0] * 3, "cpu")
        with self.assertRaises(ArithmeticError):
            MechanicalMPM(x - 0.3, vol, 0.0, RUBBER, 0.1, 1e-4, [1.0] * 3, "cpu")
        with self.assertRaises(ValueError):
            Elastic(1e6, 0.5, 1000.0)
        for every in (-1, 2.5):
            with self.assertRaises(ValueError):
                MechanicalMPM(x, vol, 0.0, RUBBER, 0.1, 1e-4, [1.0] * 3, "cpu", sort_every=every)
        m = MechanicalMPM(x, vol, 0.0, RUBBER, 0.1, 1e-4, [1.0] * 3, "cpu")
        for steps in (-1, 0.5):
            with self.assertRaises(ValueError):
                m.advance(steps)
        m = MechanicalMPM(x, vol, 0.0, RUBBER, 0.1, 1e-4, [1.0] * 3, "cpu", sort_every=2.0)     # a whole number, so allowed
        m.advance(5)
        self.assertEqual((m.step_count, m.sort_count), (5, 3))

    def test_translation_is_exact(self):
        dx, vel = 0.05, np.array([1.0, -0.7, 0.4])
        x, vol = box([0.4] * 3, [0.6] * 3, dx)
        for device in DEVICES:
            for precision, atol in (("fp64", 1e-12), ("fp32", 2e-5)):
                with self.subTest(device=device, precision=precision):
                    m = MechanicalMPM(x, vol, vel, RUBBER, dx, 2e-4, [1.0] * 3, device, precision)
                    m.advance(500)                      # crosses two cells in x
                    y, v, C, H = m.state()
                    np.testing.assert_allclose(y - x, np.broadcast_to(vel * m.time, x.shape), rtol=0, atol=atol)
                    np.testing.assert_allclose(H, 0, rtol=0, atol=atol)

    def test_free_flight_conserves_momentum(self):
        rng = np.random.default_rng(3)
        dx = 0.05
        x, vol = box([0.35] * 3, [0.65] * 3, dx)
        spin = np.cross([0.0, 3.0, 8.0], x - 0.5) + rng.normal(0, 0.3, x.shape)
        for device in DEVICES:
            with self.subTest(device=device):
                m = MechanicalMPM(x, vol, spin, RUBBER, dx, 2e-4, [1.0] * 3, device)
                a = m.balance()
                m.advance(400)
                b = m.balance()
                np.testing.assert_allclose(b["momentum"], a["momentum"], rtol=0, atol=1e-10)
                np.testing.assert_allclose(b["angular"], a["angular"], rtol=0, atol=1e-10)
                self.assertLess(b["kinetic"] + b["elastic"], 1.001 * (a["kinetic"] + a["elastic"]))

    def test_standing_wave_converges(self):
        errors = [standing_wave(n) for n in (16, 32, 64)]
        self.assertLess(errors[1], 0.5 * errors[0])
        self.assertLess(errors[2], 0.5 * errors[1])
        self.assertLess(errors[2], 0.01)

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_devices_and_graph_agree(self):
        dx = 0.4 / 16
        x, vol, X, domain = bar(0.4, 2 * dx, dx)
        v = np.zeros_like(x)
        v[:, 0] = bar_mode(X, 0.0, 0.4, STEEL.bar_speed, 0.1)[1]
        fields = []
        for device, graph in (("cpu", False), ("cuda:0", False), ("cuda:0", True)):
            m = MechanicalMPM(x, vol, v, STEEL, dx, stable_dt(STEEL, dx), domain, device)
            m.advance(60, graph=graph)
            fields.append(m.state())
        for other in fields[1:]:
            np.testing.assert_allclose(other[0], fields[0][0], rtol=0, atol=1e-14)
            np.testing.assert_allclose(other[3], fields[0][3], rtol=0, atol=1e-15)

    def test_sorting_changes_nothing_but_order(self):
        rng = np.random.default_rng(5)
        dx = 0.05
        x, vol = box([0.3] * 3, [0.6] * 3, dx)
        x = x[rng.permutation(len(x))]
        v = np.cross([0.0, 4.0, 9.0], x - 0.45)
        for device in DEVICES:
            with self.subTest(device=device):
                plain = MechanicalMPM(x, vol, v, RUBBER, dx, 2e-4, [1.0] * 3, device)
                plain.advance(60)
                for spread in (False, True):
                    m = MechanicalMPM(x, vol, v, RUBBER, dx, 2e-4, [1.0] * 3, device)
                    for _ in range(3):
                        m.sort(spread)
                        m.advance(20, graph=device != "cpu")
                    self.assertTrue(np.array_equal(np.sort(m.origin.numpy()), np.arange(len(x))))
                    self.assertFalse(np.array_equal(m.origin.numpy(), np.arange(len(x))))
                    for a, b in zip(plain.state(), m.state()):
                        np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)

    def test_matches_first_version(self):
        """The optimised transfers must reproduce the plain ones in baselines/warp_v1."""
        path = Path(__file__).resolve().parents[1] / "baselines" / "warp_v1" / "solid.py"
        spec = importlib.util.spec_from_file_location("solid_v1", path)
        v1 = importlib.util.module_from_spec(spec)
        sys.modules["solid_v1"] = v1
        spec.loader.exec_module(v1)
        rng = np.random.default_rng(7)
        dx = 0.05
        x, vol = box([0.3] * 3, [0.6] * 3, dx)
        x = (x + rng.uniform(-0.01, 0.01, x.shape))[rng.permutation(len(x))]
        v = np.cross([0.0, 4.0, 9.0], x - 0.45) + [2.0, 0.0, 0.0]
        for device in DEVICES:
            old = v1.SolidMPM(x, vol, v, RUBBER, dx, 2e-4, [1.0] * 3, device)
            old.advance(100)
            for every in (0, 30):
                with self.subTest(device=device, sort_every=every):
                    m = MechanicalMPM(x, vol, v, RUBBER, dx, 2e-4, [1.0] * 3, device, sort_every=every)
                    m.advance(45, graph=device != "cpu")
                    m.advance(55, graph=device != "cpu")
                    self.assertEqual(m.step_count, 100)
                    for a, b in zip(old.state(), m.state()):
                        np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)

    def test_cpu_threads_change_nothing(self):
        rng = np.random.default_rng(5)
        dx = 0.05
        x, vol = box([0.3, 0.6, 0.6], [2.1, 0.9, 0.9], dx)
        x = x[rng.permutation(len(x))]
        v = np.cross([0.0, 0.5, 4.0], x - [1.2, 0.75, 0.75]) + [3.0, 0.0, 0.0]
        args = (x, vol, v, RUBBER, dx, 2e-4, [2.6, 1.6, 1.6], "cpu")
        one = MechanicalMPM(*args)
        one.advance(200)
        for threads in (2, 5):
            with self.subTest(threads=threads):
                m = MechanicalMPM(*args, threads=threads)
                m.advance(200)
                for a, b in zip(one.state(), m.state()):
                    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)
        with self.assertRaises(ValueError):
            MechanicalMPM(*args, threads=2, sort_every=None)

    def test_threads_never_share_a_node(self):
        dx = 0.05
        x, vol = box([0.2] * 3, [1.55, 1.25, 1.05], dx)
        v = np.random.default_rng(2).uniform(-3, 3, x.shape)
        m = MechanicalMPM(x, vol, v, RUBBER, dx, 2e-4, [2.0, 1.6, 1.4], "cpu", threads=7)
        m.advance(m._sort_at - 1)                                       # just before the next sort
        base = np.floor((m.X.numpy() + m.u.numpy()) / dx - 0.5).astype(int)
        stencil = np.stack(np.meshgrid(*[range(3)] * 3, indexing="ij"), -1).reshape(-1, 3)
        covered = 0
        self.assertEqual(len(m._scatter_shares), 4)
        for colour in m._scatter_shares:
            owner = np.full(m.grid_shape, -1)
            for thread, (a, b) in enumerate(colour):
                nodes = np.unique((base[a:b, None] + stencil).reshape(-1, 3), axis=0)
                self.assertTrue((owner[tuple(nodes.T)] == -1).all())
                owner[tuple(nodes.T)] = thread
                covered += b - a
        self.assertEqual(covered, m.n)

    def test_unplanned_speed_triggers_a_sort(self):
        dx = 0.05
        x, vol = box([0.3] * 3, [1.5, 0.6, 0.6], dx)
        runs = []
        for threads in (1, 2):
            m = MechanicalMPM(x, vol, 0.0, RUBBER, dx, 2e-4, [2.0, 1.0, 1.0], "cpu", threads=threads)
            planned, sorts = getattr(m, "_sort_at", 0), m.sort_count
            m.v.fill_(wp.vec3d(100.0, 0.0, 0.0))        # far faster than the solver planned for
            m.advance(10)
            runs.append(m.state())
        self.assertGreater(planned, 10)
        self.assertGreater(m.sort_count, sorts)
        self.assertEqual(m.step_count, 10)
        for a, b in zip(*runs):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)

    def test_dropping_a_mirror_keeps_threads_apart(self):
        """Dropping a mirror must not postpone the next sort, because the tiles stay as they are."""
        x = [[a, 4, 4] for a in (2.75, 6.49, 10.51, 13.75)]
        v = [[a, 0, 0] for a in (0, 2.5, -2.5, 0)]
        for precision in ("fp64", "fp32"):
            m = MechanicalMPM(x, 1.0, v, Elastic(1.0, 0.0, 1.0), 1.0, 0.04, [18, 9, 9], "cpu", precision, threads=2,
                         mirrors=[(1, 1, 1), (2, 1, 1)])
            for step in range(20):
                if step in (4, 8):
                    m.drop_mirror(step // 4)
                with self.subTest(precision=precision, step=step):
                    self.assertEqual(shared_nodes(m), 0)
                m.advance(1)

    def test_dropping_a_mirror_loses_no_mass(self):
        """The same with 4096 particles, enough for two threads to collide in practice. Compared with one thread."""
        n = 2048
        counts, y = [1, n, n, 1], np.random.default_rng(7).uniform(-1, 1, (2 * n, 3)) * [0.008, 0.45, 0.45]
        x = np.repeat([[a, 4.0, 4.0] for a in (2.75, 6.49, 10.51, 13.75)], counts, axis=0)
        x[1:-1] += y
        v = np.repeat([[a, 0.0, 0.0] for a in (0, 2.43, -2.43, 0)], counts, axis=0)
        runs = []
        for threads in (1, 2, 2, 2):
            m = MechanicalMPM(x, 1 / n, v, Elastic(1.0, 0.0, 1.0), 1.0, 0.04, [18, 9, 9], "cpu", threads=threads,
                         mirrors=[(1, 1, 1), (2, 1, 1)])
            for step in range(16):
                if step in (4, 8):
                    m.drop_mirror(step // 4)
                sorts = m.sort_count
                m.advance(1)
                if m.sort_count == sorts:                       # a sort replaces the grid
                    np.testing.assert_allclose(m.grid.numpy()[3].sum(), len(x) / n, rtol=1e-12)
            runs.append((m.balance(), m.state()))
        for balance, state in runs[1:]:
            np.testing.assert_allclose(balance["momentum"], runs[0][0]["momentum"], rtol=0, atol=1e-12)
            for a, b in zip(state, runs[0][1]):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)

    def test_edge_of_the_grid(self):
        """A particle exactly on the limit is legal in both precisions, one that moves past it is not."""
        still = Elastic(1.0, 0.0, 1.0)
        for device in DEVICES:
            for precision, eps in (("fp64", 1e-12), ("fp32", 1e-4)):
                for dx in (0.001, 0.003, 0.0123, 0.1, 0.7, 1.0):        # 1 / dx rounds up or down
                    for cell, out in ((1, -1), (8, 1)):
                        with self.subTest(device=device, precision=precision, dx=dx, cell=cell):
                            def make(at, speed=0.0, every=0):
                                return MechanicalMPM([[4 * dx, at, 4 * dx]], dx**3, [0, speed, 0], still, dx, 0.1 * dx,
                                                [9 * dx] * 3, device, precision, sort_every=every)
                            edge = cell * dx
                            for at in (edge, np.nextafter(edge, 0), np.nextafter(edge, np.inf)):
                                for every in (0, None):
                                    m = make(at, every=every)
                                    m.advance(2)
                                    self.assertLess(abs(m.state()[0][0, 1] - edge), 1e-6 * dx)
                            with self.assertRaises(ArithmeticError):
                                make(edge + out * 1e-9 * dx)
                            m = make(edge, out * 10 * eps)              # one cell per unit speed and 10 steps
                            with self.assertRaises(ArithmeticError):
                                m.advance(20)

    def test_edge_allowance_never_reaches_past_the_grid(self):
        x = [[4.0, 4.0, 4.0]]
        for precision, real in (("fp64", np.float64), ("fp32", np.float32)):
            for nodes in (10, 1000, 100000):
                m = MechanicalMPM(x, 1.0, 0.0, Elastic(1.0, 0.0, 1.0), 1.0, 0.1, [nodes - 1, 9, 9], "cpu", precision)
                self.assertLess(np.floor(m._high[0] - real(0.5)) + 2, nodes)
                self.assertGreaterEqual(np.floor(m._low[0] - real(0.5)), 0)

    def test_a_long_axis_does_not_loosen_the_short_ones(self):
        """The allowance for rounding belongs to each axis, not to the longest side."""
        for device in DEVICES:
            for precision in ("fp64", "fp32"):
                for start, speed in (([2, 1, 2], -1.25), ([2, 1, 2], -0.01), ([2, 3, 2], 0.01), ([99999, 1, 2], -0.01)):
                    with self.subTest(device=device, precision=precision, start=start, speed=speed):
                        m = MechanicalMPM([start], 1.0, [0, speed, 0], Elastic(1.0, 0.0, 1.0), 1.0, 0.1, [100001, 4, 4],
                                     device, precision)
                        with self.assertRaises(ArithmeticError):
                            m.advance(1)

    def test_single_precision_input_on_the_edge(self):
        """0.027 / 0.003 is 9.0000002 when 0.027 comes in FP32. The input is judged by its own precision."""
        def make(at, kind, **options):
            return MechanicalMPM(np.array([at], dtype=kind), 1.0, 0.0, Elastic(1.0, 0.0, 1.0), 0.003, 1.2e-4, [0.03] * 3, **options)
        for device in DEVICES:
            for precision in ("fp64", "fp32"):
                for axis in range(3):
                    for edge, out in ((0.003, -1), (0.027, 1)):
                        with self.subTest(device=device, precision=precision, axis=axis, edge=edge):
                            at = [0.012] * 3
                            at[axis] = edge
                            for kind in (np.float32, np.float64):
                                m = make(at, kind, device=device, precision=precision)
                                m.advance(3)
                                self.assertLess(abs(m.state()[0][0, axis] - edge), 1e-8)
                            at[axis] = edge + out * 3e-8                # 1e-5 cells
                            for kind in (np.float32, np.float64):
                                with self.assertRaises(ArithmeticError):
                                    make(at, kind, device=device, precision=precision)

    def test_every_thread_reports_in_its_own_place(self):
        """Two threads that write to one place race, even if both write 1."""
        x, vol = box([5.0, 5.0, 5.0], [25.0, 9.0, 9.0], 1.0)
        def make(**options):
            return MechanicalMPM(x, vol, 0.0, Elastic(1.0, 0.0, 1.0), 1.0, 0.04, [40, 14, 14], "cpu", threads=4, **options)
        for t in range(4):                                              # scatter: only thread t meets bad particles
            m = make()
            u = m.u.numpy()                                             # a view
            for colour in m._scatter_shares:
                u[slice(*colour[t])] = 1e3
            self.assertTrue(u.any())
            m._team.run(m._plan, 1, m.status)
            self.assertEqual(m.status.numpy()[:, 0].tolist(), [int(i == t) for i in range(4)])
        for speed, column in ((5.0, 1), (200.0, 0)):                    # gather: every thread has something to report
            m = make()
            m.v.fill_(wp.vec3d(0.0, speed, 0.0))
            m._team.run(m._plan, 1, m.status)
            self.assertEqual(m.status.numpy()[:, column].tolist(), [1] * 4)

    def test_many_reports_at_once(self):
        """Every particle is too fast, then every particle leaves, on several threads."""
        x, vol = box([5.0, 5.0, 5.0], [25.0, 9.0, 9.0], 1.0)
        for device, threads in [("cpu", 1), ("cpu", 5)] + [("cuda:0", 1)] * CUDA:
            for _ in range(5):
                with self.subTest(device=device, threads=threads):
                    m = MechanicalMPM(x, vol, 0.0, Elastic(1.0, 0.0, 1.0), 1.0, 0.04, [40, 14, 14], device, threads=threads)
                    sorts = m.sort_count
                    m.v.fill_(wp.vec3d(5.0, 0.0, 0.0))
                    m.advance(1)
                    self.assertEqual(m.sort_count, sorts + (threads > 1))
                    m.v.fill_(wp.vec3d(0.0, 200.0, 0.0))                # 8 cells in one step
                    with self.assertRaisesRegex(ArithmeticError, f"^{len(x)} particle"):
                        m.advance(1)

    def test_leaving_the_grid_is_reported(self):
        """In a long batch, without reading the state in between, and before any index leaves the arrays."""
        for device in DEVICES:
            for precision in ("fp64", "fp32"):
                for start, vel in (([2, 4, 4], [-9, 0, 0]), ([4, 4, 7], [0, 0, 9]), ([4, 4, 4], [0, float("nan"), 0])):
                    with self.subTest(device=device, precision=precision, vel=vel):
                        m = MechanicalMPM([[4, 4, 4], start], 1.0, 0.0, Elastic(1.0, 0.0, 1.0), 1.0, 0.04, [10] * 3, device,
                                     precision)
                        v = m.v.numpy()
                        v[m.origin.numpy() == 1] = vel
                        m.v.assign(v)
                        with self.assertRaisesRegex(ArithmeticError, "input index" if np.isfinite(vel).all() else "non-finite"):
                            m.advance(200, graph=device != "cpu")
                        with self.assertRaises(ArithmeticError):
                            m.advance(1)
                        with self.assertRaises(ArithmeticError):
                            m.sort()

    @unittest.skipUnless(LIBRARY.exists(), "needs the OpenMP library")
    def test_a_short_openmp_team_is_refused(self):
        code = ("import sys; sys.path.insert(0, 'src'); from gpumpm import MechanicalMPM, Elastic; from gpumpm.scenes import box;"
                "x, v = box([.3]*3, [1.5, .6, .6], .05);"
                "MechanicalMPM(x, v, 0.0, Elastic(1e6, .3, 1e3), .05, 2e-4, [2., 1., 1.], 'cpu', threads=4).advance(5)")
        run = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True,
                             text=True, env={**os.environ, "OMP_THREAD_LIMIT": "2"})
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("fewer than the 4 threads", run.stderr)

    def test_spread_sort_separates_cell_mates(self):
        dx = 0.05
        x, vol = box([0.3] * 3, [0.6] * 3, dx)
        x = x[np.random.default_rng(5).permutation(len(x))]
        m = MechanicalMPM(x, vol, 0.0, RUBBER, dx, 2e-4, [1.0] * 3, "cpu")
        def cells():
            base = np.floor(x[m.origin.numpy()] / dx - 0.5).astype(int)
            return base @ [10000, 100, 1]
        m.sort(spread=False)
        self.assertTrue((np.diff(cells()) >= 0).all())
        m.sort(spread=True)
        order = cells()
        occupied = len(np.unique(order))
        self.assertEqual(len(np.unique(order[:occupied])), occupied)

    def test_small_strain_form_rescues_fp32(self):
        reference = standing_wave(32)
        safe = standing_wave(32, precision="fp32", form="H")
        naive = standing_wave(32, precision="fp32", form="F")
        self.assertLess(abs(safe - reference), 0.1 * reference)
        self.assertGreater(naive, safe)


if __name__ == "__main__":
    unittest.main()
