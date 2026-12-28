"""Tiny deterministic physics tests. Run with python -B check.py --device both."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys
import unittest

# Keep runtime scratch inside this folder.
root = Path(__file__).resolve().parent
cache = root / ".cache"
cache.mkdir(exist_ok=True)
for key in ("TEMP", "TMP", "TMPDIR", "TI_CACHE_HOME", "TI_OFFLINE_CACHE_FILE_PATH",
            "CUDA_CACHE_PATH"):
    os.environ[key] = str(cache)
os.environ["TI_SKIP_VERSION_CHECK"] = "ON"

import numpy as np
import taichi as ti
from thermal import Plate, HeatMPM


# Synthetic properties, not those of a real material.
CASE = Plate(nx=6, ny=4, h=0.012, depth=0.007, rho=1800., cp=800., k=36.)
DT = 0.4 * CASE.max_dt


def reference_step(c, t, q):
    """Independent dense CPU oracle. Exact cell stiffness, no gradient kernels."""
    size = (c.nx + 1) * (c.ny + 1)
    ids = np.arange(size).reshape(c.nx + 1, c.ny + 1)
    N = np.zeros((size, t.size))
    K = np.zeros((size, size))
    element = (c.k * c.depth / 6) * np.array(
        [[4, -1, -1, -2], [-1, 4, -2, -1], [-1, -2, 4, -1], [-2, -1, -1, 4]])
    # Linear basis at +/- 1/sqrt(3) in natural coordinates.
    b = 0.5 + np.array([[1, -1], [-1, 1]]) / np.sqrt(12.)
    for cell, (i, j) in enumerate(np.ndindex(c.nx, c.ny)):
        corners = ids[i:i+2, j:j+2].ravel()
        N[corners, 4*cell:4*cell+4] = np.kron(b, b)
        K[np.ix_(corners, corners)] += element
    v = c.depth * c.h**2 / 4
    cap = v * c.rho * c.cp * N.sum(axis=1)
    grid = (N @ t.ravel()) / N.sum(axis=1)
    edge = np.ones(ids.shape, dtype=bool)
    edge[1:-1, 1:-1] = False
    if c.wall is not None:
        grid[edge.ravel()] = c.wall
    power = v * (N @ q.ravel()) - K @ grid
    inc = DT * power / cap
    if c.wall is not None:
        inc[edge.ravel()] = 0
    return t + (N.T @ inc).reshape(t.shape), grid, power, cap


def close(actual, expected, atol=2e-11):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, equal_nan=False)


class ThermalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.free = HeatMPM(CASE)
        cls.fixed = HeatMPM(replace(CASE, wall=298.))

    def test_thermal_guard(self):
        self.free.reset(291.)
        for bad in (0., -1., float("nan"), 1.01 * CASE.max_dt):
            with self.assertRaises(ValueError):
                self.free.step(bad)
        with self.assertRaises(ValueError):
            self.free.reset(290., np.inf)
        with self.assertRaises(ValueError):
            replace(CASE, cp=0.)
        self.assertAlmostEqual(replace(CASE, h=CASE.h/2).max_dt, CASE.max_dt/4)

    def test_uniform_temperature(self):
        m = self.free
        m.reset(311.25)
        m.step(CASE.max_dt)
        close(m.particles(), 311.25)
        close(m.temperature.to_numpy(), 311.25)

    def test_uniform_source(self):
        m = self.free
        q = 2.6e6
        m.reset(290., q)
        for _ in range(5):
            m.step(DT)
        close(m.particles(), 290. + 5*DT*q/(CASE.rho*CASE.cp))

    def test_dense_oracle(self):
        rng = np.random.default_rng(2026)
        for m in (self.free, self.fixed):
            with self.subTest(wall=m.case.wall):
                t = rng.uniform(290, 340, m.shape)
                q = rng.uniform(0, 3e6, m.shape)
                truth, grid, power, cap = reference_step(m.case, t, q)
                m.reset(t, q)
                m.step(DT)
                close(m.cap.to_numpy().ravel(), cap, 1e-13)
                close(m.temperature.to_numpy().ravel(), grid)
                close(m.power.to_numpy().ravel(), power)
                close(m.particles(), truth)
                # Includes power absorbed by the thermostat at constrained nodes.
                received = m.capacity * np.sum(m.particles() - t)
                close(received, np.sum(m.delta.to_numpy() * m.cap.to_numpy()))

    def test_insulated_hot_spot(self):
        m = self.free
        x, y = m.positions().transpose(3, 0, 1, 2) / CASE.h
        t = 290. + 40*np.exp(-((x-2.5)**2 + (y-2.1)**2))
        m.reset(t)
        for _ in range(12):
            m.step(DT)
        out = m.particles()
        close(m.capacity * np.sum(out - t), 0.)
        self.assertLess(out.max(), t.max())
        self.assertLess(out.std(), t.std())

    def test_insulated_cosine_decay(self):
        # Neumann eigenmode, constant in y. P2G of a G2P increment multiplies
        # this grid mode by (2+cos(theta))/3 for exact Q1 quadrature.
        m = self.free
        theta = np.pi / CASE.nx
        mode = np.cos(theta * np.arange(CASE.nx+1))[:, None]
        m.reset(300. + 10*np.cos(theta * m.positions()[..., 0] / CASE.h))
        m.step(DT)
        t0 = m.temperature.to_numpy() - 300.    # pre-step grid, time zero
        close(t0, np.broadcast_to(t0[0, 0]*mode, t0.shape))
        self.assertGreater(t0[0, 0], 9.)
        steps = 12
        for _ in range(steps):
            m.step(DT)
        amplitude = m.temperature.to_numpy() - 300.
        fo = CASE.k * DT / (CASE.rho * CASE.cp * CASE.h**2)
        decay = 1 - 4*fo*np.sin(theta/2)**2 * (2+np.cos(theta))/3
        close(amplitude, t0 * decay**steps)
        continuum = np.exp(-fo * theta**2 * steps)
        error = abs(amplitude[0, 0] / t0[0, 0] / continuum - 1)
        self.assertLess(error, 0.03)
        print(f"normalized amplitude error vs continuum {100*error:.4f}% ... ", end="")

    def test_wall_and_interior_source(self):
        m = self.fixed
        m.reset(298., 1.44e6)
        m.step(DT)
        delta = m.delta.to_numpy()
        close(delta[[0, -1], :], 0.)
        close(delta[:, [0, -1]], 0.)
        close(delta[1:-1, 1:-1], DT)
        self.assertGreater(m.particles().min(), 298.)


def run(device):
    target = ti.cpu if device == "cpu" else ti.cuda
    ti.init(arch=target, enable_fallback=False, default_fp=ti.f64,
            offline_cache=False, fast_math=False, device_memory_GB=0.25)
    if ti.cfg.arch != target:
        raise RuntimeError(f"Requested {target}, got {ti.cfg.arch}")
    print(f"Testing {ti.cfg.arch}, {CASE.nx} x {CASE.ny} cells, FP64", flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ThermalTests)
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    # Separate comparison: full particle histories for mixed heating + fixed walls.
    m = ThermalTests.fixed
    x, y = m.positions().transpose(3, 0, 1, 2) / CASE.h
    m.reset(298. + 2*x + y, 1e6 * (x + y))
    history = []
    for _ in range(12):
        m.step(DT)
        history.append(m.particles())
    ti.reset()
    return np.stack(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="cpu")
    device = parser.parse_args().device
    if device == "both":
        cpu = run("cpu")
        gpu = run("cuda")
        close(cpu, gpu)
        print(f"CPU vs CUDA, {cpu.size} temperatures: max |difference| "
              f"= {np.max(np.abs(cpu - gpu)):.4e} K")
    else:
        run(device)
