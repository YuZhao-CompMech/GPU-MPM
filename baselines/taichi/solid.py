# Same scheme as src/gpumpm/mechanical.py with the elastic law, written separately in Taichi. The particle/grid layout
# follows Taichi's mpm128 example (Apache-2.0, LICENSE-Taichi.txt).
"""3-D Neo-Hookean MLS-MPM in Taichi: cross-check and multithreaded CPU baseline. FP64."""
import numpy as np
import taichi as ti


@ti.data_oriented
class SolidMPM:
    def __init__(self, x, volume, velocity, young, poisson, rho, dx, dt, grid_shape):
        self.n, self.dx, self.dt, self.rho, self.volume = len(x), dx, dt, rho, volume
        self.mu = young / (2 * (1 + poisson))
        self.lam = 2 * self.mu * poisson / (1 - 2 * poisson)
        self.X, self.u, self.v = (ti.Vector.field(3, ti.f64, self.n) for _ in range(3))
        self.C, self.H = (ti.Matrix.field(3, 3, ti.f64, self.n) for _ in range(2))
        self.grid = ti.Vector.field(4, ti.f64, grid_shape)
        self.X.from_numpy(np.asarray(x, dtype=np.float64))
        self.v.from_numpy(np.broadcast_to(np.asarray(velocity, dtype=np.float64), x.shape).copy())

    @ti.func
    def stencil(self, p):
        pos = (self.X[p] + self.u[p]) / self.dx
        base = ti.floor(pos - 0.5).cast(int)
        f = pos - base
        w = ti.Matrix.rows([0.5 * (1.5 - f)**2, 0.75 - (f - 1.0)**2, 0.5 * (f - 0.5)**2])
        return base, f, w

    @ti.kernel
    def step(self):
        for I in ti.grouped(self.grid):
            self.grid[I] = ti.Vector.zero(ti.f64, 4)
        for p in self.X:
            base, f, w = self.stencil(p)
            H = self.H[p]
            minors = (H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0] + H[1, 1] * H[2, 2] - H[1, 2] * H[2, 1]
                      + H[0, 0] * H[2, 2] - H[0, 2] * H[2, 0])
            tau = (self.mu * (H + H.transpose() + H @ H.transpose())
                   + self.lam * ti.log(1.0 + H.trace() + minors + H.determinant()) * ti.Matrix.identity(ti.f64, 3))
            m = self.rho * self.volume
            A = m * self.C[p] - (4 * self.dt * self.volume / self.dx**2) * tau
            for a, b, c in ti.static(ti.ndrange(3, 3, 3)):
                offset = ti.Vector([a, b, c])
                wt = w[a, 0] * w[b, 1] * w[c, 2]
                mv = wt * (m * self.v[p] + A @ ((offset - f) * self.dx))
                self.grid[base + offset] += ti.Vector([mv[0], mv[1], mv[2], wt * m])
        for I in ti.grouped(self.grid):
            g = self.grid[I]
            if g[3] > 0:
                self.grid[I] = ti.Vector([g[0] / g[3], g[1] / g[3], g[2] / g[3], g[3]])
        for p in self.X:
            base, f, w = self.stencil(p)
            vel, B = ti.Vector.zero(ti.f64, 3), ti.Matrix.zero(ti.f64, 3, 3)
            for a, b, c in ti.static(ti.ndrange(3, 3, 3)):
                offset = ti.Vector([a, b, c])
                g = self.grid[base + offset]
                gv = w[a, 0] * w[b, 1] * w[c, 2] * ti.Vector([g[0], g[1], g[2]])
                vel += gv
                B += gv.outer_product(offset - f)
            L = 4 / self.dx * B
            self.v[p], self.C[p] = vel, L
            self.u[p] += self.dt * vel
            self.H[p] += self.dt * (L + L @ self.H[p])
