"""Physics checks for heat conduction in a body at rest."""
import unittest

import numpy as np
import warp as wp

from gpumpm import COPPER, Conductor, Elastic, JohnsonCook, ThermalMPM, ThermoMechanicalMPM
from gpumpm.analytic import heated_square, slab
from gpumpm.scenes import box, stable_dt, whole_steps
from gpumpm.thermal import longest_step

wp.config.log_level = wp.LOG_WARNING
DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
METAL = Conductor(rho=1800.0, heat_capacity=800.0, conductivity=36.0)
PURE = Conductor(rho=8960.0, heat_capacity=385.0, conductivity=400.0)
DX = 0.012
LOW, SIZE = 2, np.array([6, 4, 5])
DOMAIN = (SIZE + 4) * DX


def block(**options):
    x, volume = box([LOW * DX] * 3, (LOW + SIZE) * DX, DX)
    return x, volume, dict(material=METAL, dx=DX, dt=0.8 * longest_step(METAL, DX), domain=DOMAIN, **options)


def planes(*held):
    """All six faces of `block`, insulated, except those in `held`: {(axis, side): temperature}."""
    held = held[0] if held else {}
    return [(d, (LOW if s == 1 else LOW + SIZE[d]) * DX, s, held.get((d, s))) for d in range(3) for s in (1, -1)]


def reference_step(x, volume, T, grad, q, walls, dt):
    """The same step, computed independently of the solver: images behind the walls are real extra particles, and the shape
    functions are written as one formula in the distance. Returns temperature and gradient."""
    c, inv = METAL, 1 / DX
    y, V, t, g, s, own = x, np.full(len(x), volume), T, grad, q, np.arange(len(x))
    for axis, at, _, value in walls:
        near = abs(y[:, axis] - at) < 2.6 * DX         # all that reach the node behind the wall
        z, h = y[near].copy(), g[near].copy()
        z[:, axis] = 2 * at - z[:, axis]
        h[:, axis] *= -1
        sign = 1 if value is None else -1
        image = t[near] if value is None else 2 * value - t[near]
        y, V, t, g, s = (np.concatenate(pair) for pair in ((y, z), (V, V[near]), (t, image), (g, sign * h), (s, sign * s[near])))
    nodes = DX * np.stack(np.meshgrid(*[np.arange(-2, n + 7) for n in SIZE], indexing="ij"), -1).reshape(-1, 3)
    r = nodes[None] - y[:, None]
    d = abs(r) * inv
    N = np.where(d < 0.5, 0.75 - d**2, np.where(d < 1.5, 0.5 * (1.5 - d)**2, 0)).prod(axis=2)
    dN = 4 * inv**2 * N[:, :, None] * r                             # gradient of the moving least squares fit
    mass = c.rho * V @ N
    use = mass > 0
    power = (V * s) @ N - c.conductivity * np.einsum("p,pnd,pd->n", V, dN, g)
    gain = np.divide(dt * power, mass * c.heat_capacity, out=np.zeros_like(mass), where=use)
    new = np.divide((c.rho * V * t) @ N, mass, out=np.zeros_like(mass), where=use) + gain
    return T + (N @ gain)[own], np.einsum("pnd,n->pd", dN, new)[own]


class ThermalTests(unittest.TestCase):
    def test_step_matches_a_dense_calculation_with_images(self):
        rng = np.random.default_rng(2026)
        x, volume, args = block()
        T, q = rng.uniform(290, 340, len(x)), rng.uniform(0, 3e6, len(x))
        for held in (None, {}, {(0, 1): 298.0, (0, -1): 298.0, (1, 1): 298.0}, {(2, -1): 310.0}):
            walls = [] if held is None else planes(held)
            t, g = reference_step(x, volume, T, np.zeros_like(x), q, walls, 0.0)
            for _ in range(3):
                t, g = reference_step(x, volume, t, g, q, walls, args["dt"])
            for device in DEVICES:
                with self.subTest(held=held, device=device):
                    m = ThermalMPM(x, volume, temperature=T, source=q, walls=walls, device=device, **args)
                    m.advance(3)
                    np.testing.assert_allclose(m.temperature(), t, rtol=0, atol=1e-10)

    def test_same_conduction_as_the_coupled_solver(self):
        """A stiff body without thermal expansion stays at rest. Then both solvers must give the same temperatures."""
        metal = JohnsonCook(young=1e4, poisson=0.0, rho=1000.0, a=1e9, heat_capacity=1.0, conductivity=20.0, T_ref=300.0)
        dx, domain = 0.1, [1.0, 1.0, 1.0]
        x, volume = box([0.2] * 3, [0.8] * 3, dx)
        T = 300 + 10 * np.cos(4 * x[:, 0]) * np.sin(3 * x[:, 1]) + 5 * x[:, 2]
        dt = min(longest_step(metal, dx), stable_dt(metal, dx))
        for device in DEVICES:
            for precision, atol in (("fp64", 1e-10), ("fp32", 1e-4)):
                with self.subTest(device=device, precision=precision):
                    one = ThermalMPM(x, volume, metal, dx, dt, domain, T, device=device, precision=precision)
                    two = ThermoMechanicalMPM(x, volume, 0.0, metal, dx, dt, domain, temperature=T, device=device, precision=precision)
                    one.advance(50)
                    two.advance(50)
                    self.assertGreater(abs(one.temperature() - T).max(), 1.0)
                    np.testing.assert_allclose(one.temperature(), two.state()[-1], rtol=0, atol=atol)

    def test_uniform_states(self):
        q = 2.6e6
        for device in DEVICES:
            for walls in ([], planes()):
                with self.subTest(device=device, walls=len(walls)):
                    x, volume, args = block(device=device, walls=walls)
                    m = ThermalMPM(x, volume, temperature=311.25, **args)
                    m.advance(5)
                    np.testing.assert_allclose(m.temperature(), 311.25, rtol=0, atol=1e-10)
                    m = ThermalMPM(x, volume, temperature=290.0, source=q, **args)
                    m.advance(5)
                    want = 290.0 + m.time * q / (METAL.rho * METAL.heat_capacity)
                    np.testing.assert_allclose(m.temperature(), want, rtol=0, atol=1e-10)
                    nodes = m.nodal()
                    np.testing.assert_allclose(nodes[np.isfinite(nodes)], want, rtol=0, atol=1e-10)

    def test_insulated_body_conserves_heat(self):
        for device in DEVICES:
            for walls in ([], planes()):
                with self.subTest(device=device, walls=len(walls)):
                    x, volume, args = block(device=device, walls=walls)
                    T = 290.0 + 40 * np.exp(-((x / DX - [4.5, 4.1, 3.7])**2).sum(axis=1))
                    m = ThermalMPM(x, volume, temperature=T, **args)
                    start = m.heat()
                    m.advance(30)
                    np.testing.assert_allclose(m.heat(), start, rtol=1e-12)
                    self.assertLess(m.temperature().std(), 0.8 * T.std())

    def slab(self, n, axis, time, device="cpu"):
        """A slab along `axis` whose first face jumps from 293.15 K to 500 K. Returns the RMS error."""
        length = 0.05
        dx = length / n
        size, low = np.array([3, 3, 3]), 2
        size[axis] = n
        x, volume = box([low * dx] * 3, (low + size) * dx, dx)
        walls = [(d, (low if s == 1 else low + size[d]) * dx, s, 500.0 if (d, s) == (axis, 1) else None)
                 for d in range(3) for s in (1, -1)]
        dt, steps = whole_steps(time, longest_step(PURE, dx))
        m = ThermalMPM(x, volume, PURE, dx, dt, (size + 2 * low) * dx, 293.15, walls=walls, before=293.15, device=device)
        m.advance(steps)
        return np.sqrt(np.mean((m.temperature() - slab(x[:, axis] - low * dx, time, length, PURE.diffusivity, 293.15, 500.0))**2))

    def test_slab_converges_to_series(self):
        errors = [self.slab(n, 0, 0.5) for n in (10, 20, 40)]
        self.assertLess(errors[1], 0.35 * errors[0])
        self.assertLess(errors[2], 0.35 * errors[1])
        np.testing.assert_allclose([self.slab(20, axis, 0.5) for axis in (1, 2)], errors[1], rtol=1e-10)

    def test_wall_jump_reaches_uniform_state(self):
        """Any number of faces jumps to 500 K. In the end the whole block has 500 K, particles and nodes, and the order
        of the walls does not matter. Particles are checked too, because a wrong start can stay in them unseen by the nodes.

        Where three walls meet, the last thousandths of a kelvin take many more steps: a field that changes its sign from
        cell to cell in all three directions is nearly invisible to the grid.
        """
        faces = [(d, s) for d in range(3) for s in (1, -1)]
        for held, atol in (([(0, 1)], 1e-6), ([(0, 1), (1, 1)], 1e-3), ([(0, 1), (1, 1), (2, 1)], 0.01), (faces, 0.01)):
            ends = []
            for device in DEVICES:
                for order in (1, -1):
                    with self.subTest(faces=len(held), device=device, order=order):
                        x, volume, args = block(device=device, walls=planes(dict.fromkeys(held, 500.0))[::order])
                        m = ThermalMPM(x, volume, temperature=293.15, before=293.15, **args)
                        m.advance(4000)
                        ends.append(m.temperature())
                        nodes = m.nodal()
                        np.testing.assert_allclose(ends[-1], 500.0, rtol=0, atol=atol)
                        np.testing.assert_allclose(nodes[np.isfinite(nodes)], 500.0, rtol=0, atol=atol)
                        np.testing.assert_allclose(ends[-1], ends[0], rtol=0, atol=1e-9)

    def test_steady_square_centre(self):
        side, errors = 0.02, []
        for n in (6, 12):
            dx = side / n
            x, volume = box([2 * dx] * 3, [2 * dx + side, 2 * dx + side, 5 * dx], dx)
            walls = [(d, at, s, 293.15) for d in (0, 1) for at, s in ((2 * dx, 1), (2 * dx + side, -1))] + [(2, 2 * dx, 1, None), (2, 5 * dx, -1, None)]
            m = ThermalMPM(x, volume, PURE, dx, longest_step(PURE, dx), [side + 4 * dx] * 2 + [7 * dx], 293.15, 1e9, walls, device="cpu")
            m.advance(8 * n * n)
            exact = heated_square(side / 2, side / 2, side, 1e9, 400.0, 293.15)
            self.assertAlmostEqual(float(exact), 366.8213, places=3)
            errors.append(abs(m.nodal()[2 + n // 2, 2 + n // 2, 3] - exact))
            np.testing.assert_allclose(m.nodal()[2, 2:3 + n, 3], 293.15, rtol=0, atol=1e-10)
        self.assertLess(errors[0], 4.0)
        self.assertLess(errors[1], 0.35 * errors[0])

    def test_guards(self):
        x, volume, args = block()
        ThermalMPM(x, volume, device="cpu", **args)
        for wrong in (dict(dt=0.0), dict(dt=1.3 * args["dt"]), dict(dt=np.nan), dict(temperature=np.nan), dict(temperature=-1.0),
                      dict(source=np.inf), dict(domain=SIZE * DX), dict(material=Elastic(1e9, 0.3, 1000.0)),
                      dict(material=JohnsonCook(1e9, 0.3, 1000.0, a=1e6)), dict(walls=[(0, 2.5 * DX, 1, None)]),
                      dict(walls=[(0, 3 * DX, 1, None)]), dict(walls=[(3, 2 * DX, 1, None)]), dict(walls=[(0, 2 * DX, 1, -5.0)]),
                      dict(before=-1.0), dict(before=0.0), dict(before=np.nan), dict(before=np.inf)):
            with self.subTest(**wrong), self.assertRaises(ValueError):
                ThermalMPM(x, volume, device="cpu", **{**args, **wrong})
        with self.assertRaises(ValueError):
            Conductor(1000.0, 0.0, 1.0)
        self.assertGreater(longest_step(COPPER, 1e-3), 0)


if __name__ == "__main__":
    unittest.main()
