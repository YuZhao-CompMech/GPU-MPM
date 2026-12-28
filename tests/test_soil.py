"""Physics checks for Drucker-Prager soil, gravity and the floor with friction."""
import math
import unittest

import numpy as np
import warp as wp

from gpumpm.materials import COPPER, DruckerPrager, Elastic, material_point
from gpumpm.mechanical import MechanicalMPM
from gpumpm.scenes import box, stable_dt
from gpumpm.thermomechanical import ThermoMechanicalMPM

wp.config.log_level = wp.LOG_WARNING
CUDA = wp.is_cuda_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA else [])
SOIL = DruckerPrager(young=20e6, poisson=0.3, rho=2000.0, friction=30.0)
CLAY = DruckerPrager(young=20e6, poisson=0.3, rho=2000.0, friction=20.0, cohesion=10e3)
G = 9.81


def under(material, pressure):
    """Start history of a material point under equal pressure from all sides."""
    v = -pressure / material.bulk
    return dict(v=v, grown=-v)


def shear(rate, gradient=(0, 2)):
    L = np.zeros((3, 3))
    L[gradient] = rate
    return L


class MaterialTests(unittest.TestCase):
    def test_plane_strain_strength_is_mohr_coulomb(self):
        """Simple shear at constant volume, without dilation, so the mean stress stays."""
        for material in (SOIL, CLAY):
            for precision, rtol in (("fp64", 1e-9), ("fp32", 1e-4)):
                with self.subTest(friction=material.friction, precision=precision):
                    s, h = material_point(material, shear(1.0), 0.2, 2000, precision, under(material, 50e3))
                    phi = math.radians(material.friction)
                    alpha, _, k = material.cone
                    dev = s - np.trace(s) / 3 * np.eye(3)
                    np.testing.assert_allclose(np.sqrt((dev**2).sum() / 2), k - alpha * np.trace(s) / 3, rtol=rtol)
                    # The stress along the third axis is only nearly the mean of the others: elastic strains are finite.
                    low, _, high = np.sort(np.linalg.eigvalsh(s))
                    np.testing.assert_allclose((high - low) / 2, -(high + low) / 2 * math.sin(phi)
                                               + material.cohesion * math.cos(phi), rtol=1e-3)
                    np.testing.assert_allclose(np.trace(s) / 3, -50e3, rtol=max(rtol, 1e-3))
                    self.assertGreater(h["ep"], 0.1)

    def test_slope_of_the_elastic_part(self):
        strain = 1e-4
        s, h = material_point(SOIL, shear(strain), 1.0, 50, start=under(SOIL, 50e3))
        np.testing.assert_allclose(s[0, 2], SOIL.lame[1] * strain, rtol=1e-3)
        self.assertEqual(h["ep"], 0.0)

    def test_steady_flow_grows_at_the_dilation_angle(self):
        """Mohr-Coulomb soil that flows in plane strain grows by sin(dilation angle) per unit of shear, by definition
        of the angle. Under such a flow the pressure stays, and the stress is that of the friction angle. The expected values
        use the angles alone, not the constants of the cone. Elastic strains are finite, so they hold within 1 %.
        """
        for device in DEVICES:
            for precision in ("fp64", "fp32"):
                for friction, dilation in ((30.0, 10.0), (30.0, 30.0), (20.0, 0.0)):
                    with self.subTest(device=device, precision=precision, friction=friction, dilation=dilation):
                        soil = DruckerPrager(young=20e6, poisson=0.3, rho=2000.0, friction=friction, dilation=dilation)
                        rate = math.sin(math.radians(dilation))
                        flow = np.diag([(1 + rate) / 2, 0.0, (rate - 1) / 2])       # shear 1, volume `rate`
                        s, h = material_point(soil, flow, 0.1, 1000, precision, under(soil, 500e3), device)
                        t, g = material_point(soil, flow, 0.1, 1000, precision, h, device)
                        self.assertLess(np.trace(t) / 3, -300e3)
                        self.assertEqual(g["opened"], 0.0)
                        np.testing.assert_allclose(g["grown"] - h["grown"], 0.1 * rate, rtol=0.01, atol=1e-12)
                        np.testing.assert_allclose(g["v"], h["v"], rtol=0, atol=0.01 * 0.1 * rate + 1e-6)
                        low, _, high = np.sort(np.linalg.eigvalsh(t))
                        np.testing.assert_allclose((high - low) / (high + low), -math.sin(math.radians(friction)), rtol=3e-3)

    def test_rotation_leaves_the_stress_alone(self):
        spin = np.array([[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        for device in DEVICES:
            for time, steps in ((1.0, 50), (1.0, 500), (5.0, 1)):           # the last one is 10 rad in one step
                s, h = material_point(SOIL, spin, time, steps, start=under(SOIL, 50e3), device=device)
                np.testing.assert_allclose(s, -50e3 * np.eye(3), atol=1e-3)
                self.assertEqual(h["ep"], 0.0)

    def test_dilation_at_constant_volume_raises_the_pressure(self):
        """tau grows by mu (g - d), the pressure by kappa beta d, and tau = alpha p. This gives the plastic shear d."""
        soil = DruckerPrager(young=20e6, poisson=0.3, rho=2000.0, friction=30.0, dilation=10.0)
        alpha, beta, _ = soil.cone
        mu, start, strain = soil.lame[1], 50e3, 0.01
        s, h = material_point(soil, shear(strain), 1.0, 2000, start=under(soil, start))
        d = (mu * strain - alpha * start) / (mu + soil.bulk * alpha * beta)
        np.testing.assert_allclose(h["ep"], d / math.sqrt(3), rtol=1e-2)
        np.testing.assert_allclose(-np.trace(s) / 3, start + soil.bulk * beta * d, rtol=1e-2)
        J = soil.jacobian(**{k: np.array([v]) for k, v in h.items()})
        np.testing.assert_allclose(J, 1.0, atol=1e-12)
        # Mohr-Coulomb again: sin 30. Not exact, because the pressure keeps growing and with it the elastic strain along
        # the third axis, while the match of the two laws assumes plastic strain only.
        low, _, high = np.sort(np.linalg.eigvalsh(s))
        np.testing.assert_allclose((high - low) / (high + low), -0.5, rtol=0.03)

    def test_soil_pulled_apart_carries_stress_only_after_closing(self):
        for precision, atol in (("fp64", 1e-6), ("fp32", 5.0)):
            for soil in (SOIL, CLAY):
                with self.subTest(precision=precision, cohesion=soil.cohesion):
                    limit = soil.cohesion / math.tan(math.radians(soil.friction))
                    pull = np.diag([0.02, 0.05, 0.03])
                    s, h = material_point(soil, pull, 1.0, 400, precision)
                    np.testing.assert_allclose(s, limit * np.eye(3), atol=atol + 1e-3 * limit)
                    open_J = float(np.exp(h["v"] + h["opened"] + h["grown"]))
                    np.testing.assert_allclose(open_J, np.exp(0.1), rtol=1e-4)
                    s, h = material_point(soil, -0.97 * pull, 1.0, 400, precision, h)
                    np.testing.assert_allclose(s, limit * np.eye(3), atol=atol + 1e-3 * limit)
                    s, h = material_point(soil, -0.05 * np.eye(3), 1.0, 400, precision, h)
                    volume = math.log(open_J) - 0.097 - 0.15
                    np.testing.assert_allclose(np.trace(s) / 3, soil.bulk * volume, rtol=2e-3)

    def test_guards(self):
        for wrong in (dict(friction=0.0), dict(friction=30.0, dilation=31.0), dict(friction=95.0), dict(friction=10.0, cohesion=-1.0)):
            with self.assertRaises(ValueError):
                DruckerPrager(1e6, 0.3, 2000.0, **wrong)
        with self.assertRaises(ValueError):
            SOIL.at_rest([1e5], ratio=0.1)
        for wrong in (dict(vertical=[1e5], axis=3), dict(vertical=[1e5], axis=-1), dict(vertical=[math.nan]), dict(vertical=[1e5], ratio=math.nan)):
            with self.assertRaises(ValueError):
                SOIL.at_rest(**wrong)
        s = SOIL.cauchy(**{"opened": np.zeros(1), "ep": np.zeros(1), **SOIL.at_rest([1e5])})
        np.testing.assert_allclose(s[0], -1e5 * np.diag([0.5, 0.5, 1.0]), rtol=1e-6, atol=1e-6)


def layer(device, precision="fp64", threads=1, tilt=0.0, friction=1.0, size=(4, 4, 10), material=SOIL, start=True, **options):
    """A block of soil between mirrors, on a floor z = 3 dx."""
    dx = 0.5
    low = np.array([3, 3, 3])
    x, vol = box(low * dx, (low + size) * dx, dx)
    walls = [(d, at * dx, s) for d in (0, 1) for at, s in ((3, 1), (3 + size[d], -1))]
    history = material.at_rest(material.rho * G * ((3 + size[2]) * dx - x[:, 2])) if start else None
    m = MechanicalMPM(x, vol, 0.0, material, dx, stable_dt(material, dx), (low * 2 + size) * dx, device, precision,
                      threads=threads, mirrors=walls, gravity=[0, 0, -G], floor=(2, 3 * dx, friction), history=history, **options)
    return x, m


class SolverTests(unittest.TestCase):
    def test_soil_at_rest_stays_at_rest(self):
        for device in DEVICES:
            for precision in ("fp64", "fp32"):
                with self.subTest(device=device, precision=precision):
                    x, m = layer(device, precision)
                    m.advance(1000)
                    y, v, _, *h = m.state()
                    depth = 13 * 0.5 - x[:, 2]
                    weight = SOIL.rho * G * depth
                    s = m.cauchy(*h)
                    self.assertLess(abs(y - x).max(), 1e-5)                         # 7 mm if gravity came at once
                    np.testing.assert_allclose(s[:, 2, 2], -weight, atol=0.01 * weight.max())
                    np.testing.assert_allclose(s[:, 0, 0], 0.5 * s[:, 2, 2], atol=0.01 * weight.max())
                    self.assertEqual(h[4].max(), 0.0)

    def block(self, height, slope, friction, device, precision, threads=1, velocity=0.0):
        """An elastic block, 8 cells long, on a slope. Its start stress carries the weight."""
        dx, size = 0.1, np.array([8, 3, height])
        material = DruckerPrager(20e6, 0.3, 2000.0, 30.0, cohesion=1e6)         # never yields here
        low = np.array([4, 3, 3])
        x, vol = box(low * dx, (low + size) * dx, dx)
        t = math.radians(slope)
        gravity = np.array([G * math.sin(t), 0, -G * math.cos(t)])
        history = material.at_rest(-material.rho * gravity[2] * ((3 + height) * dx - x[:, 2]), ratio=0)
        return x, MechanicalMPM(x, vol, velocity, material, dx, stable_dt(material, dx, 3.0), [3.0, 0.9, 1.5], device, precision,
                                threads=threads, sort_every=200, mirrors=[(1, 3 * dx, 1), (1, 6 * dx, -1)],
                                gravity=gravity, floor=(2, 3 * dx, friction), history=history)

    def test_block_slides_and_sticks_as_coulomb_says(self):
        """a = g (sin - mu cos), and no motion below the friction angle.

        The sticking block is flat. A tall one with a slope near the friction angle can keep vibrating and creep, as
        elastic bodies under Coulomb friction do without damping, see docs/soil.md.
        """
        for device, precision, threads in [(d, p, 1) for d in DEVICES for p in ("fp64", "fp32")] + [("cpu", "fp64", 4)]:
            for height, slope, friction in ((4, 30, 0.0), (4, 30, 0.3), (4, 45, 0.5), (2, 30, 0.6), (4, 20, 0.7)):
                with self.subTest(device=device, precision=precision, threads=threads, slope=slope, friction=friction):
                    x, m = self.block(height, slope, friction, device, precision, threads)
                    m.advance(round(0.4 / m.dt))
                    t = math.radians(slope)
                    expected = G * (math.sin(t) - friction * math.cos(t))
                    y, v = m.state()[:2]
                    if expected > 0:
                        np.testing.assert_allclose(v[:, 0].mean() / m.time, expected, rtol=0.01)
                        np.testing.assert_allclose((y - x)[:, 0].mean() * 2 / m.time**2, expected, rtol=0.01)
                    else:
                        self.assertLess(abs(y - x).max(), 1e-3)
                        self.assertLess(abs(v[:, 0].mean()), 1e-3)

    def test_floor_does_not_pull(self):
        """A block that moves up leaves the floor and flies free. Its energy, with that of its height, stays."""
        for device in DEVICES:
            x, m = self.block(4, 0, 0.5, device, "fp64", velocity=np.array([1.0, 0.0, 1.0]))
            start = m.balance()
            m.advance(round(0.1 / m.dt))
            s = m.state()
            np.testing.assert_allclose(s[1].mean(axis=0), [1.0, 0.0, 1.0 - G * m.time], atol=0.01)
            end = m.balance(s)
            total = [sum(b[k] for k in ("kinetic", "elastic", "potential")) for b in (start, end)]
            np.testing.assert_allclose(total[1] - total[0], 0, atol=0.01 * start["kinetic"])

    def test_floor_stops_what_falls_below_something_that_rises(self):
        """Both particles share the grid nodes at the floor, and together they move up. The lower one must stay above."""
        for device in DEVICES:
            for precision in ("fp64", "fp32"):
                for threads in (1, 4) if device == "cpu" else (1,):
                    with self.subTest(device=device, precision=precision, threads=threads):
                        m = MechanicalMPM([[4.0, 4.0, 3.001], [4.0, 4.0, 4.4]], 0.125, [[0, 0, -5.0], [0, 0, 30.0]], SOIL, 1.0, 0.003,
                                          [9.0] * 3, device, precision, threads=threads, floor=(2, 3.0, 0.4))
                        m.advance(1)
                        self.assertGreater(m.state()[0][0, 2], 3.0)

    def test_floor_acts_along_itself_only_by_friction(self):
        """Two particles pass each other above the floor and hardly touch it. No friction or a tiny normal impulse means
        no change along the floor, so also no loss of energy."""
        for device in DEVICES:
            for precision, rtol in (("fp64", 1e-6), ("fp32", 1e-5)):
                ends = []
                for floor in (None, (2, 3.0, 0.0), (2, 3.0, 0.4)):
                    m = MechanicalMPM([[4.0, 4.0, 3.001], [4.0, 4.0, 4.4]], 0.125, [[10.0, 5.0, -1e-6], [-10.0, 0, 6e-6]], SOIL,
                                      1.0, 0.003, [9.0] * 3, device, precision, floor=floor)
                    m.advance(1)
                    ends.append((m.state()[1][:, :2], m.balance()["kinetic"]))
                for v, kinetic in ends[1:]:
                    with self.subTest(device=device, precision=precision):
                        np.testing.assert_allclose(v, ends[0][0], rtol=rtol)
                        np.testing.assert_allclose(kinetic, ends[0][1], rtol=rtol)

    def test_floor_impulse_obeys_the_contact_laws(self):
        """One step of particles with random velocities, many of them close to the floor. Nothing gets through, the floor
        never pulls, friction stays within its limit, and the grid gains no energy."""
        soil = DruckerPrager(1e3, 0.3, 2000.0, 30.0)                # soft: only the grid and the floor act in one step
        for device in DEVICES:
            for axis in (0, 1, 2):
                for lift in (-20.0, 0.0, 10.0):
                    with self.subTest(device=device, axis=axis, lift=lift):
                        rng = np.random.default_rng(1)
                        x = rng.uniform(3.0, 7.0, (300, 3))
                        x[:, axis] = 3 + 1.4 * rng.uniform(0, 1, 300) ** 3 + 1e-9
                        v = rng.uniform(-40, 40, (300, 3))
                        v[:, axis] += lift
                        one, two, smooth = [MechanicalMPM(x, 0.1, v, soil, 1.0, 0.005, [10.0] * 3, device, floor=floor)
                                            for floor in (None, (axis, 3.0, 0.4), (axis, 3.0, 0.0))]
                        for m in (one, two, smooth):
                            m.advance(1)
                        push = two.balance()["momentum"] - one.balance()["momentum"]
                        self.assertGreater(two.state()[0][:, axis].min(), 3.0)
                        self.assertGreater(push[axis], 0.0)
                        self.assertLessEqual(np.linalg.norm(np.delete(push, axis)), 0.4 * push[axis] * (1 + 1e-9))
                        # Energy is compared on the grid, because the way back to the particles loses some in any case.
                        mass = one.grid.numpy()[3]
                        free, held = [(mass * m.grid.numpy()[:3] ** 2).sum() for m in (one, two)]
                        self.assertLess(held, free)
                        # Without friction only the velocities normal to the floor change.
                        self.assertGreater(smooth.state()[0][:, axis].min(), 3.0)
                        along = [np.delete(m.state()[1], axis, axis=1) for m in (one, smooth)]
                        np.testing.assert_allclose(along[1], along[0], rtol=0, atol=1e-12)

    def test_spinning_block_keeps_its_volume(self):
        """A free block turns by 8 rad. Its volume holds the small stretch by its own spin, for any time step.

        The law sees I + dt L. For a prescribed rotation this would grow by (dt spin)^2 per step, here 0.032 and 0.016 in
        total. In the solver the forces that hold the block together make the particles move along chords of their circles.
        """
        soil = DruckerPrager(10e6, 0.3, 1900.0, 20.0, cohesion=1e6)
        dx, spin = 0.5, 2.0
        low = np.array([7, 3, 7]) * dx
        x, vol = box(low, low + [4.0, 1.5, 4.0], dx)
        arm = x - x.mean(axis=0)
        v = spin * np.column_stack([-arm[:, 2], np.zeros(len(x)), arm[:, 0]])
        mean = []
        for dt in (0.002, 0.001):
            m = MechanicalMPM(x, vol, v, soil, dx, dt, [11.0, 4.5, 11.0], "cpu", mirrors=[(1, 1.5, 1), (1, 3.0, -1)])
            for _ in range(2):
                m.advance(round(2.0 / dt))
                mean.append(soil.jacobian(*m.state()[3:]).mean() - 1)
        np.testing.assert_allclose(mean, 1e-3, atol=3e-4)       # rho spin^2 r^2 / kappa is of this size

    def test_floor_on_any_axis(self):
        """The same slide with the axes in turn."""
        dx, size, low = 0.1, np.array([6, 3, 3]), np.array([4, 3, 3])
        material = Elastic(20e6, 0.3, 2000.0)
        x, vol = box(low * dx, (low + size) * dx, dx)
        ends = []
        for turn in range(3):
            axis = [(d + turn) % 3 for d in range(3)]                           # old axis d becomes axis[d]
            place, gravity, domain = np.empty_like(x), np.empty(3), np.empty(3)
            place[:, axis], gravity[axis], domain[axis] = x, [5.0, 0.0, -8.0], [2.0, 0.9, 1.0]
            for threads in (1, 4):
                m = MechanicalMPM(place, vol, 0.0, material, dx, stable_dt(material, dx, 2.0), domain, "cpu", threads=threads,
                                  mirrors=[(axis[1], 0.3, 1), (axis[1], 0.6, -1)], gravity=gravity, floor=(axis[2], 0.3, 0.4))
                m.advance(300)
                ends.append(m.state()[0][:, axis])
        self.assertGreater((ends[0] - x)[:, 0].mean(), 0.004)       # 1.8 m/s2
        for y in ends[1:]:
            np.testing.assert_allclose(y, ends[0], rtol=0, atol=1e-10)

    def test_guards(self):
        args = [[0.5] * 3], 1e-3, 0.0, SOIL, 0.1, 1e-6, [1.0] * 3, "cpu"
        for wrong in (dict(gravity=1.0), dict(floor=(2, 0.33, 0.5)), dict(floor=(2, 0.3, -0.5)), dict(floor=(2, 0.6, 0.5)),
                      dict(floor=(2, 0.3, 0.5), mirrors=[(2, 0.4, 1)]), dict(history=dict(theta=1.0))):
            with self.subTest(**wrong), self.assertRaises(ValueError):
                MechanicalMPM(*args, **wrong)
        with self.assertRaisesRegex(ValueError, "Gravity together with heat conduction"):
            ThermoMechanicalMPM([[0.5] * 3], 1e-3, 0.0, COPPER, 0.1, 1e-6, [1.0] * 3, device="cpu", gravity=[0, 0, -G])
        with self.assertRaisesRegex(ValueError, "start temperatures"):
            ThermoMechanicalMPM([[0.5] * 3], 1e-3, 0.0, COPPER, 0.1, 1e-6, [1.0] * 3, device="cpu", history=dict(theta=100.0))


if __name__ == "__main__":
    unittest.main()
