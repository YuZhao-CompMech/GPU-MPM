# Frozen first version of the elastic solver in src/gpumpm/mechanical.py, kept as the "before" of the benchmarks.
# Quadratic B-spline MLS-MPM with APIC transfers, after Hu et al. (2018) and the
# Taichi mpm128 example (Apache-2.0). Rewritten for Warp in 3-D with SI units, a
# displacement-gradient formulation and selectable precision.
"""Explicit 3-D elastic MPM with moving particles.

Particles store the displacement u and H = F - I. Stress waves in metals have strains
near 1e-4 and displacements near 1e-6 m, so in FP32 the textbook variables x and F lose
most of their digits to the constant parts X and I. `form="F"` keeps x and F for comparison.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
from types import SimpleNamespace

import numpy as np
import warp as wp


@dataclass(frozen=True)
class Material:
    young: float
    poisson: float
    rho: float

    def __post_init__(self):
        if not (self.young > 0 and self.rho > 0 and -1 < self.poisson < 0.5):
            raise ValueError("Check Young's modulus, density and Poisson ratio")

    @property
    def lame(self):
        mu = self.young / (2 * (1 + self.poisson))
        return 2 * mu * self.poisson / (1 - 2 * self.poisson), mu

    @property
    def bar_speed(self):
        return math.sqrt(self.young / self.rho)

    @property
    def wave_speed(self):
        lam, mu = self.lame
        return math.sqrt((lam + 2 * mu) / self.rho)


@lru_cache(maxsize=None)
def kernels(precision, form):
    """Build one set of kernels per precision and strain measure."""
    real = {"fp64": wp.float64, "fp32": wp.float32}[precision]
    vec3 = wp.types.vector(3, real)
    vec4 = wp.types.vector(4, real)
    mat33 = wp.types.matrix((3, 3), real)
    small = {"H": True, "F": False}[form]

    @wp.func
    def log1p(x: real):
        # Kahan's identity, accurate for |x| far below machine epsilon.
        y = real(1.0) + x
        d = y - real(1.0)
        if d == real(0.0):
            return x
        return x * wp.log(y) / d

    @wp.func
    def kirchhoff(S: mat33, lam: real, mu: real):
        """Compressible Neo-Hookean: mu (F F^T - I) + lam ln(J) I."""
        eye = wp.identity(3, dtype=real)
        if small:
            minors = (S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0] + S[1, 1] * S[2, 2]
                      - S[1, 2] * S[2, 1] + S[0, 0] * S[2, 2] - S[0, 2] * S[2, 0])
            volumetric = wp.trace(S) + minors + wp.determinant(S)       # J - 1
            return mu * (S + wp.transpose(S) + S * wp.transpose(S)) + lam * log1p(volumetric) * eye
        return mu * (S * wp.transpose(S) - eye) + lam * wp.log(wp.determinant(S)) * eye

    @wp.func
    def weights(f: vec3):
        half = real(0.5)
        a = vec3(real(1.5) - f[0], real(1.5) - f[1], real(1.5) - f[2])
        b = vec3(f[0] - real(1.0), f[1] - real(1.0), f[2] - real(1.0))
        c = vec3(f[0] - half, f[1] - half, f[2] - half)
        q = real(0.75)
        # Row n holds the weights of stencil node n along x, y and z.
        return mat33(half * a[0] * a[0], half * a[1] * a[1], half * a[2] * a[2],
                     q - b[0] * b[0], q - b[1] * b[1], q - b[2] * b[2],
                     half * c[0] * c[0], half * c[1] * c[1], half * c[2] * c[2])

    @wp.kernel(module="unique")
    def p2g(X: wp.array(dtype=vec3), u: wp.array(dtype=vec3), v: wp.array(dtype=vec3), C: wp.array(dtype=mat33),
            S: wp.array(dtype=mat33), volume: wp.array(dtype=real), rho: real, lam: real, mu: real,
            dt: real, dx: real, inv_dx: real, grid: wp.array3d(dtype=vec4)):
        p = wp.tid()
        pos = (X[p] + u[p]) * inv_dx
        i = wp.int32(wp.floor(pos[0] - real(0.5)))
        j = wp.int32(wp.floor(pos[1] - real(0.5)))
        k = wp.int32(wp.floor(pos[2] - real(0.5)))
        f = pos - vec3(real(i), real(j), real(k))
        w = weights(f)
        m = rho * volume[p]
        A = m * C[p] - (real(4.0) * dt * inv_dx * inv_dx * volume[p]) * kirchhoff(S[p], lam, mu)
        base = m * v[p] - A * (f * dx)
        A = A * dx
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    wt = w[a, 0] * w[b, 1] * w[c, 2]
                    mv = wt * (base + A * vec3(real(a), real(b), real(c)))
                    wp.atomic_add(grid, i + a, j + b, k + c, vec4(mv[0], mv[1], mv[2], wt * m))

    @wp.kernel(module="unique")
    def grid_velocity(grid: wp.array3d(dtype=vec4)):
        i, j, k = wp.tid()
        g = grid[i, j, k]
        if g[3] > real(0.0):
            s = real(1.0) / g[3]
            grid[i, j, k] = vec4(g[0] * s, g[1] * s, g[2] * s, g[3])

    @wp.kernel(module="unique")
    def g2p(grid: wp.array3d(dtype=vec4), dt: real, dx: real, inv_dx: real,
            X: wp.array(dtype=vec3), u: wp.array(dtype=vec3), v: wp.array(dtype=vec3),
            C: wp.array(dtype=mat33), S: wp.array(dtype=mat33)):
        p = wp.tid()
        pos = (X[p] + u[p]) * inv_dx
        i = wp.int32(wp.floor(pos[0] - real(0.5)))
        j = wp.int32(wp.floor(pos[1] - real(0.5)))
        k = wp.int32(wp.floor(pos[2] - real(0.5)))
        f = pos - vec3(real(i), real(j), real(k))
        w = weights(f)
        vel = vec3()
        B = mat33()
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    g = grid[i + a, j + b, k + c]
                    gv = (w[a, 0] * w[b, 1] * w[c, 2]) * vec3(g[0], g[1], g[2])
                    vel += gv
                    B += wp.outer(gv, vec3(real(a), real(b), real(c)) - f)
        L = (real(4.0) * inv_dx) * B
        v[p] = vel
        C[p] = L
        u[p] = u[p] + dt * vel
        # F_new = (I + dt L) F. The same line updates H = F - I with one extra term.
        if small:
            S[p] = S[p] + dt * (L + L * S[p])
        else:
            S[p] = S[p] + dt * (L * S[p])

    return SimpleNamespace(real=real, vec3=vec3, vec4=vec4, mat33=mat33, p2g=p2g,
                           grid_velocity=grid_velocity, g2p=g2p)


class SolidMPM:
    """Particles are given in a box [0, domain]. Keep them two cells away from its faces."""

    def __init__(self, x, volume, velocity, material: Material, dx, dt, domain,
                 device=None, precision="fp64", form="H"):
        self.material, self.dx, self.dt = material, float(dx), float(dt)
        self.precision, self.form = precision, form
        self.device = wp.get_device(device)
        self.k = kernels(precision, form)
        x = np.asarray(x, dtype=np.float64)
        velocity = np.broadcast_to(np.asarray(velocity, dtype=np.float64), x.shape)
        self.x0, self.n = x.copy(), len(x)
        self.volume0 = np.broadcast_to(np.asarray(volume, dtype=np.float64), (self.n,)).copy()
        self.grid_shape = tuple(int(math.ceil(s / dx - 1e-9)) + 1 for s in domain)
        speed = np.sqrt((velocity**2).sum(axis=1)).max(initial=0.0)
        self.courant = self.dt * (material.wave_speed + speed) / self.dx
        if not 0 < self.courant <= 0.5:
            raise ValueError(f"Courant number {self.courant:.3f} is outside (0, 0.5]")
        if (self.volume0 <= 0).any():
            raise ValueError("Particle volumes must be positive")
        self._check_inside(x)
        k = self.k
        npreal = np.float64 if precision == "fp64" else np.float32
        with wp.ScopedDevice(self.device):
            fixed, moving = (x, np.zeros_like(x)) if form == "H" else (np.zeros_like(x), x)
            self.X = wp.array(fixed.astype(npreal), dtype=k.vec3)
            self.u = wp.array(moving.astype(npreal), dtype=k.vec3)
            self.v = wp.array(velocity.astype(npreal), dtype=k.vec3)
            self.C = wp.zeros(self.n, dtype=k.mat33)
            start = np.zeros((self.n, 3, 3)) if form == "H" else np.tile(np.eye(3), (self.n, 1, 1))
            self.S = wp.array(start.astype(npreal), dtype=k.mat33)
            self.volume = wp.array(self.volume0.astype(npreal), dtype=k.real)
            self.grid = wp.zeros(self.grid_shape, dtype=k.vec4)
        self.step_count = 0
        self._graph = None

    def _check_inside(self, x):
        upper = (np.array(self.grid_shape) - 2) * self.dx
        if not np.isfinite(x).all() or (x < self.dx).any() or (x > upper).any():
            raise ArithmeticError("Particle outside the safe part of the grid")

    @property
    def time(self):
        return self.step_count * self.dt

    def _launch(self):
        k, r = self.k, self.k.real
        lam, mu = self.material.lame
        dt, dx, inv = r(self.dt), r(self.dx), r(1.0 / self.dx)
        self.grid.zero_()
        wp.launch(k.p2g, self.n, device=self.device,
                  inputs=[self.X, self.u, self.v, self.C, self.S, self.volume, r(self.material.rho),
                          r(lam), r(mu), dt, dx, inv], outputs=[self.grid])
        wp.launch(k.grid_velocity, self.grid_shape, device=self.device, inputs=[self.grid])
        wp.launch(k.g2p, self.n, device=self.device, inputs=[self.grid, dt, dx, inv, self.X],
                  outputs=[self.u, self.v, self.C, self.S])

    def advance(self, steps, graph=False):
        if graph:
            if not self.device.is_cuda:
                raise ValueError("Graph replay requires a CUDA device")
            if self._graph is None:
                for kernel in (self.k.p2g, self.k.grid_velocity, self.k.g2p):
                    wp.load_module(kernel.module, device=self.device)
                with wp.ScopedCapture(device=self.device) as capture:
                    self._launch()
                self._graph = capture.graph
            for _ in range(steps):
                wp.capture_launch(self._graph)
        else:
            for _ in range(steps):
                self._launch()
        self.step_count += steps

    def state(self):
        """Checked host copies in FP64: position, velocity, affine matrix C and H = F - I."""
        x, v, C, S = (a.numpy().astype(np.float64) for a in (self.u, self.v, self.C, self.S))
        if self.form == "H":
            x += self.x0
        self._check_inside(x)
        H = S if self.form == "H" else S - np.eye(3)
        if not all(np.isfinite(a).all() for a in (v, C, H)):
            raise FloatingPointError("Non-finite particle state")
        if (np.linalg.det(np.eye(3) + H) <= 0).any():
            raise ArithmeticError("Inverted particle")
        return x, v, C, H

    def cauchy(self, H):
        lam, mu = self.material.lame
        eye = np.eye(3)
        J = np.linalg.det(eye + H)
        tau = mu * (H + H.transpose(0, 2, 1) + H @ H.transpose(0, 2, 1))
        return (tau + lam * np.log(J)[:, None, None] * eye) / J[:, None, None]

    def balance(self, state=None):
        """Totals of mass, momentum, angular momentum (about the origin) and energy."""
        x, v, C, H = state or self.state()
        m = self.material.rho * self.volume0
        lam, mu = self.material.lame
        eye = np.eye(3)
        logJ = np.log(np.linalg.det(eye + H))
        # tr(F^T F) - 3 = 2 tr H + H:H
        W = 0.5 * mu * (2 * np.trace(H, axis1=1, axis2=2) + (H**2).sum(axis=(1, 2)) - 2 * logJ) \
            + 0.5 * lam * logJ**2
        inertia = self.dx**2 / 4            # quadratic B-spline APIC
        spin = np.stack([C[:, 2, 1] - C[:, 1, 2], C[:, 0, 2] - C[:, 2, 0],
                         C[:, 1, 0] - C[:, 0, 1]], axis=1) * inertia
        return dict(mass=m.sum(), momentum=(m[:, None] * v).sum(axis=0),
                    angular=(m[:, None] * (np.cross(x, v) + spin)).sum(axis=0),
                    kinetic=0.5 * np.sum(m * ((v**2).sum(axis=1) + inertia * (C**2).sum(axis=(1, 2)))),
                    elastic=float(np.sum(self.volume0 * W)))
