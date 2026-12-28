# Taichi P2G / grid / G2P layout follows
# Taichi v1.7.4 examples/simulation/mpm128.py (Apache-2.0, LICENSE-Taichi.txt).
# Changed to stationary Q1 particles, scalar heat transport and thermal BCs.
"""Explicit 2-D thermal MPM on a filled rectangular grid. SI units, FP64."""
from dataclasses import dataclass
import math

import numpy as np
import taichi as ti


@dataclass(frozen=True)
class Plate:
    nx: int
    ny: int
    h: float                 # side of a square cell, m
    depth: float             # out-of-plane thickness, m
    rho: float               # kg/m^3
    cp: float                # J/(kg K)
    k: float                 # W/(m K)
    wall: float | None = None  # all sides fixed at this K, or all insulated

    def __post_init__(self):
        if any(type(n) is not int or n < 2 for n in (self.nx, self.ny)):
            raise ValueError("Need at least two cells in each direction")
        for v in (self.h, self.depth, self.rho, self.cp, self.k):
            if not math.isfinite(v) or v <= 0:
                raise ValueError("Geometry and material constants must be positive")
        if self.wall is not None and not math.isfinite(self.wall):
            raise ValueError("Non-finite wall temperature")

    @property
    def max_dt(self):
        # Conservative guard for this full, constant-property Q1 mesh only.
        return 0.25 * self.h**2 * self.rho * self.cp / self.k


def quadrature(h):
    """Four offsets inside a unit square, weights and physical gradients."""
    a = (1 - 1 / math.sqrt(3)) / 2
    uv = np.array([(x, y) for x in (a, 1-a) for y in (a, 1-a)])
    wx, wy = np.stack([1 - uv, uv], axis=-1).transpose(1, 0, 2)
    w = wx[:, :, None] * wy[:, None, :]
    dw = np.array([-1., 1.]) / h
    grad = np.stack([dw[None, :, None] * wy[:, None, :],
                     wx[:, :, None] * dw[None, None, :]], axis=-1)
    return uv, w, grad


@ti.data_oriented
class HeatMPM:
    """Store particle temperatures. Grid values are scratch for the current step."""
    def __init__(self, c: Plate):
        self.case = c
        self.nx, self.ny = c.nx, c.ny
        self.fixed = c.wall is not None
        self.wall = 0.0 if c.wall is None else float(c.wall)
        self.volume = c.h**2 * c.depth / 4
        self.capacity = c.rho * c.cp * self.volume
        self.kv = c.k * self.volume
        grid = (c.nx + 1, c.ny + 1)
        self.shape = (c.nx, c.ny, 4)
        self.temp = ti.field(ti.f64, self.shape)
        self.source = ti.field(ti.f64, self.shape)     # W/m^3
        self.cap = ti.field(ti.f64, grid)              # J/K
        self.energy = ti.field(ti.f64, grid)           # J
        self.temperature = ti.field(ti.f64, grid)      # K, before update
        self.power = ti.field(ti.f64, grid)            # W, before constraints
        self.delta = ti.field(ti.f64, grid)            # K
        # Every cell has the same four particle offsets. No stencil search.
        self.uv, w, grad = quadrature(c.h)
        self.w = ti.field(ti.f64, w.shape)
        self.grad = ti.Vector.field(2, ti.f64, w.shape)
        self.w.from_numpy(w)
        self.grad.from_numpy(grad)
        self._assemble_capacity()
        self.ready = False

    def positions(self):
        cells = np.moveaxis(np.indices(self.shape[:2]), 0, -1)
        return self.case.h * (cells[:, :, None, :] + self.uv)

    def reset(self, temperature, source=0.0):
        """Scalars or arrays broadcastable to (nx, ny, 4). Constant source in time."""
        def values(v):
            a = np.broadcast_to(np.asarray(v, dtype=np.float64), self.shape)
            if not np.isfinite(a).all():
                raise ValueError("Non-finite particle input")
            return a.copy()
        t, q = values(temperature), values(source)
        self.temp.from_numpy(t)
        self.source.from_numpy(q)
        self.ready = True

    @ti.kernel
    def _assemble_capacity(self):
        for i, j, g in self.temp:
            for a, b in ti.static(ti.ndrange(2, 2)):
                self.cap[i+a, j+b] += self.capacity * self.w[g, a, b]

    @ti.func
    def _pinned(self, i, j):
        return self.fixed and (i == 0 or j == 0 or i == self.nx or j == self.ny)

    @ti.kernel
    def _advance(self, dt: ti.f64):
        for I in ti.grouped(self.energy):
            self.energy[I] = 0.0
            self.power[I] = 0.0

        # P2G: scatter thermal energy and heat generation to shared nodes.
        for i, j, g in self.temp:
            for a, b in ti.static(ti.ndrange(2, 2)):
                w = self.w[g, a, b]
                self.energy[i+a, j+b] += w * self.capacity * self.temp[i, j, g]
                self.power[i+a, j+b] += w * self.volume * self.source[i, j, g]
        for i, j in self.cap:
            t = self.energy[i, j] / self.cap[i, j]
            self.temperature[i, j] = self.wall if self._pinned(i, j) else t

        # Weak diffusion term: -sum_p V_p k grad(N_i) dot grad(T)_p.
        for i, j, g in self.temp:
            grad_t = ti.Vector.zero(ti.f64, 2)
            for a, b in ti.static(ti.ndrange(2, 2)):
                grad_t += self.grad[g, a, b] * self.temperature[i+a, j+b]
            for a, b in ti.static(ti.ndrange(2, 2)):
                self.power[i+a, j+b] -= self.kv * self.grad[g, a, b].dot(grad_t)

        for i, j in self.cap:
            d = dt * self.power[i, j] / self.cap[i, j]
            self.delta[i, j] = 0.0 if self._pinned(i, j) else d

        # FLIP: transfer increments. Replacing temperature would smooth it even at dt=0.
        for i, j, g in self.temp:
            inc = 0.0
            for a, b in ti.static(ti.ndrange(2, 2)):
                inc += self.w[g, a, b] * self.delta[i+a, j+b]
            self.temp[i, j, g] += inc

    def step(self, dt):
        if not self.ready:
            raise RuntimeError("Call reset before advancing")
        if not math.isfinite(dt) or not 0 < dt <= self.case.max_dt:
            raise ValueError(f"Require 0 < dt <= {self.case.max_dt:.6g} s")
        self._advance(dt)

    def particles(self):
        t = self.temp.to_numpy()
        if not np.isfinite(t).all():
            raise FloatingPointError("Non-finite particle temperature")
        return t
