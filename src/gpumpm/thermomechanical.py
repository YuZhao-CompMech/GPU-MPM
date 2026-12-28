"""MPM with moving particles and temperature: `mechanical.py` plus the conduction of `thermal.py`.

`ThermoMechanicalMPM` is a `MechanicalMPM`, with its time step, particle order and threads. Its kernels move momentum with
the functions of `mechanical.py` and heat with those of `thermal.py`, in one pass over the particles. Only the coupling is
written here: conduction uses the present volume, and the material law gets the temperature. The law then heats
the particle by plastic work and lets temperature change the stress. All outer surfaces are insulated.
"""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import warp as wp

from .mechanical import MechanicalMPM, kernels
from .thermal import conduction, longest_step


@lru_cache(maxsize=None)
def conducting_kernels(precision, law):
    base = kernels(precision, law)
    real, vec3, mat33 = base.real, base.vec3, base.mat33
    locate, scatter, gather = base.locate, base.scatter, base.gather
    inside, watch = base.inside, base.watch
    Params, History, stress, update = law.Params, law.History, law.stress, law.update
    heat = conduction(precision, heat=4, power=5)
    scatter_heat, heat_flux, warm, gather_heat = heat.scatter_heat, heat.heat_flux, heat.warm, heat.gather_heat

    @wp.kernel(module="unique", enable_backward=False)
    def p2g(X: wp.array(dtype=vec3), u: wp.array(dtype=vec3), v: wp.array(dtype=vec3), C: wp.array(dtype=mat33),
            history: wp.array(dtype=History), volume: wp.array(dtype=real), grad: wp.array(dtype=vec3), q: Params,
            dt: real, dx: real, inv_dx: real, low: vec3, high: vec3, grid: wp.array4d(dtype=real),
            status: wp.array(dtype=wp.int32)):
        p = wp.tid()
        if not inside(X[p] + u[p], inv_dx, low, high):
            wp.atomic_max(status, 0, 1)
            return
        n, f = locate(X[p] + u[p], inv_dx)
        h = history[p]
        m = q.rho * volume[p]
        A = dx * (m * C[p] - (real(4.0) * dt * inv_dx * inv_dx * volume[p]) * stress(q, h))
        scatter(grid, n, f, m, v[p], A)
        now = volume[p] * (real(1.0) + h.j)
        scatter_heat(grid, n, f, m, h.theta, heat_flux(now, q.kappa, grad[p], inv_dx))

    @wp.kernel(module="unique", enable_backward=False)
    def grid_update(grid: wp.array4d(dtype=real), dt: real):
        i, j, k = wp.tid()
        m = grid[3, i, j, k]
        if m > real(0.0):
            s = real(1.0) / m
            for d in range(3):
                grid[d, i, j, k] = grid[d, i, j, k] * s
            warm(grid, i, j, k, s, dt)

    @wp.kernel(module="unique", enable_backward=False)
    def g2p(grid: wp.array4d(dtype=real), q: Params, dt: real, inv_dx: real, low: vec3, high: vec3,
            X: wp.array(dtype=vec3), u: wp.array(dtype=vec3), v: wp.array(dtype=vec3), C: wp.array(dtype=mat33),
            history: wp.array(dtype=History), grad: wp.array(dtype=vec3), limit: real, status: wp.array(dtype=wp.int32)):
        p = wp.tid()
        if not inside(X[p] + u[p], inv_dx, low, high):
            return
        n, f = locate(X[p] + u[p], inv_dx)
        vel, L = gather(grid, n, f, inv_dx)
        gain, slope = gather_heat(grid, n, f, inv_dx)
        grad[p] = slope
        v[p] = vel
        C[p] = L
        u[p] = u[p] + dt * vel
        watch(X[p] + u[p], vel, inv_dx, low, high, limit, status)
        h = history[p]
        h.theta = h.theta + gain                # first conduction, then the material
        history[p] = update(q, L, h, dt)

    return SimpleNamespace(**{**vars(base), "p2g": p2g, "grid_velocity": grid_update, "g2p": g2p})


class ThermoMechanicalMPM(MechanicalMPM):
    """`MechanicalMPM` with temperature, for materials such as `JohnsonCook`.

    `temperature` is the initial field in kelvin, one value or one per particle. Inside, particles store
    theta = T - T_ref. `state` returns kelvin, and `cauchy` and `balance` expect it. Start temperatures come from
    `temperature` only, so `history` must not contain theta.
    """

    thermal = True

    def __init__(self, x, volume, velocity, material, dx, dt, domain, temperature=None, **options):
        if not material.thermal:
            raise ValueError(f"{type(material).__name__} has no temperature. Use MechanicalMPM")
        if "theta" in (options.get("history") or {}):
            raise ValueError("Give start temperatures as `temperature`, not as theta in `history`")
        self.conduct = material.conductivity > 0
        self.channels = 6 if self.conduct else 4
        if self.conduct:
            self.names = (*self.names, "grad")
            if dt > longest_step(material, dx):
                raise ValueError("The time step is too long for heat conduction")
        start = np.broadcast_to(np.asarray(material.T_ref if temperature is None else temperature, float), (len(x),))
        if not np.isfinite(start).all() or (start <= 0).any():
            raise ValueError("Temperatures must be positive")
        self._start = start - material.T_ref
        super().__init__(x, volume, velocity, material, dx, dt, domain, **options)

    def _make_kernels(self, law):
        if not self.conduct:
            return super()._make_kernels(law)
        if self.gravity.any():
            raise ValueError("Gravity together with heat conduction is not available")
        return conducting_kernels(self.precision, law)

    def _make_state(self):
        history = self.history.numpy()
        history["theta"] = self._start
        self.history.assign(history)
        if self.conduct:
            self.grad = wp.zeros(self.n, dtype=self.k.vec3, device=self.device)
            self._first_gradient()

    def _first_gradient(self):
        """Particles carry the gradient of the last step, so the first step needs one made here."""
        moved = (self.v, self.C, self.u, self.history)
        keep = [wp.clone(a) for a in moved]
        self._step()
        for a, b in zip(moved, keep):
            wp.copy(a, b)
        self.status.zero_()     # the particles are back. One that leaves in this step will do so again in the first real one

    def _p2g(self, fields, thread=0, **options):
        if not self.conduct:
            return super()._p2g(fields, thread, **options)
        X, u, v, C, history, volume, _, grad = fields
        k, r = self.k, self.k.real
        return wp.launch(k.p2g, len(X), device=self.device, outputs=[self.grid, self._reports[thread]], **options,
                         inputs=[X, u, v, C, history, volume, grad, self.params, r(self.dt), r(self.dx), r(1.0 / self.dx),
                                 k.vec3(*self._low), k.vec3(*self._high)])

    def _update_grid(self, grid, **options):
        if not self.conduct:
            return super()._update_grid(grid, **options)
        return wp.launch(self.k.grid_velocity, grid.shape[1:], device=self.device,
                         inputs=[grid, self.k.real(self.dt)], **options)

    def _g2p(self, fields, thread=0, **options):
        if not self.conduct:
            return super()._g2p(fields, thread, **options)
        X, u, v, C, history, _, _, grad = fields
        k, r = self.k, self.k.real
        return wp.launch(k.g2p, len(X), device=self.device, **options,
                         outputs=[u, v, C, history, grad, r(self._limit), self._reports[thread]],
                         inputs=[self.grid, self.params, r(self.dt), r(1.0 / self.dx), k.vec3(*self._low),
                                 k.vec3(*self._high), X])

    def state(self):
        """As in `MechanicalMPM`, with the temperature in kelvin as the last entry. For `JohnsonCook`:
        position, velocity, C, E = b - I, J - 1, plastic strain, temperature."""
        *rest, theta = super().state()
        return *rest, theta + self.material.T_ref

    def cauchy(self, *history):
        *rest, T = history
        return super().cauchy(*rest, T - self.material.T_ref)

    def balance(self, state=None):
        """Totals. `heat` is the thermal energy above T_ref. Without thermal expansion, kinetic +
        elastic + heat / work_to_heat is constant, apart from transfer losses."""
        *rest, T = state or self.state()
        theta, m = T - self.material.T_ref, self.material.rho * self.volume0
        return dict(super().balance((*rest, theta)), heat=float(np.sum(m * self.material.heat_capacity * theta)))
