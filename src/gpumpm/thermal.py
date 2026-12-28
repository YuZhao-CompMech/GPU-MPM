"""Explicit 3-D heat conduction with material points.

The first part, `conduction`, is the conduction itself. `ThermalMPM` below uses it for a body at rest, and
`ThermoMechanicalMPM` for moving particles, so both solve the same equations with the same code.

A particle stores theta = T - T_ref and the temperature gradient of the last step. One step is

    P2G    heat m theta and conduction power -V k grad(T) . grad(N) to the nodes, both divided by the heat capacity
    grid   temperature = heat / mass, increment = dt power / mass, then walls
    G2P    the increment to the particle, and the gradient of the new temperature

Particles get increments, not temperatures. Taking over the temperature would smooth the field in every step.
"""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import warp as wp

from .grid import stencil
from .materials import numbers


def longest_step(material, dx):
    """Stability limit of explicit conduction, in seconds."""
    return dx**2 / (8 * material.diffusivity)


@lru_cache(maxsize=None)
def conduction(precision, heat, power):
    """Warp functions for conduction. `heat` and `power` are the grid channels to use."""
    n, shape = numbers(precision), stencil(precision)
    real, vec3, weights = n.real, n.vec3, shape.weights

    @wp.func
    def scatter_heat(grid: wp.array4d(dtype=real), n: wp.vec3i, f: vec3, m: real, theta: real, flux: vec3):
        """Heat m theta and conduction power flux . (offset - f)."""
        wx, wy, wz = weights(f[0]), weights(f[1]), weights(f[2])
        for a in range(3):
            for b in range(3):
                wab = wx[a] * wy[b]
                for c in range(3):
                    w = wab * wz[c]
                    r = vec3(real(a), real(b), real(c)) - f
                    wp.atomic_add(grid, heat, n[0] + a, n[1] + b, n[2] + c, w * m * theta)
                    wp.atomic_add(grid, power, n[0] + a, n[1] + b, n[2] + c, w * wp.dot(flux, r))

    @wp.func
    def heat_flux(volume: real, kappa: real, grad: vec3, inv_dx: real):
        """The `flux` for `scatter_heat`. In MLS-MPM the gradient of a shape function is 4 / dx^2 N (offset - f) dx."""
        return -(real(4.0) * inv_dx * volume * kappa) * grad

    @wp.func
    def warm(grid: wp.array4d(dtype=real), i: wp.int32, j: wp.int32, k: wp.int32, s: real, dt: real):
        """Turn heat and power of a node into its new temperature and the increment. s = 1 / mass."""
        gain = dt * s * grid[power, i, j, k]
        grid[power, i, j, k] = gain
        grid[heat, i, j, k] = grid[heat, i, j, k] * s + gain

    @wp.func
    def gather_heat(grid: wp.array4d(dtype=real), n: wp.vec3i, f: vec3, inv_dx: real):
        """Temperature increment and new temperature gradient at a particle."""
        wx, wy, wz = weights(f[0]), weights(f[1]), weights(f[2])
        gain, grad = real(0.0), vec3()
        for a in range(3):
            for b in range(3):
                wab = wx[a] * wy[b]
                for c in range(3):
                    w = wab * wz[c]
                    i, j, k = n[0] + a, n[1] + b, n[2] + c
                    gain = gain + w * grid[power, i, j, k]
                    grad = grad + (w * grid[heat, i, j, k]) * (vec3(real(a), real(b), real(c)) - f)
        return gain, (real(4.0) * inv_dx) * grad

    return SimpleNamespace(scatter_heat=scatter_heat, heat_flux=heat_flux, warm=warm, gather_heat=gather_heat)


# ---------------------------------------------------------------- a body at rest

MASS, HEAT, POWER = 0, 1, 2             # grid channels of `ThermalMPM`


@lru_cache(maxsize=None)
def thermal_kernels(precision):
    n, shape, heat = numbers(precision), stencil(precision), conduction(precision, HEAT, POWER)
    real, vec3, weights, locate = n.real, n.vec3, shape.weights, shape.locate
    scatter_heat, heat_flux, warm, gather_heat = heat.scatter_heat, heat.heat_flux, heat.warm, heat.gather_heat

    @wp.kernel(module="unique", enable_backward=False)
    def p2g(X: wp.array(dtype=vec3), volume: wp.array(dtype=real), theta: wp.array(dtype=real), grad: wp.array(dtype=vec3),
            source: wp.array(dtype=real), rho: real, kappa: real, inv_dx: real, grid: wp.array4d(dtype=real)):
        p = wp.tid()
        n, f = locate(X[p], inv_dx)
        m = rho * volume[p]
        wx, wy, wz = weights(f[0]), weights(f[1]), weights(f[2])
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    w = wx[a] * wy[b] * wz[c]
                    wp.atomic_add(grid, MASS, n[0] + a, n[1] + b, n[2] + c, w * m)
                    wp.atomic_add(grid, POWER, n[0] + a, n[1] + b, n[2] + c, w * volume[p] * source[p])
        scatter_heat(grid, n, f, m, theta[p], heat_flux(volume[p], kappa, grad[p], inv_dx))

    @wp.kernel(module="unique", enable_backward=False)
    def wall(grid: wp.array4d(dtype=real), axis: wp.int32, node: wp.int32, inward: wp.int32, held: wp.int32, theta: real):
        """Fold the grid sums at a wall, as if the body went on behind it as its own image.

        At an insulated wall the image has the same temperatures. At a wall held at `theta` it is as much colder
        as the body is hotter, so the wall itself stays at `theta`.
        """
        a, b = wp.tid()
        plane, inner, ghost = wp.vec3i(node, a, b), wp.vec3i(node + inward, a, b), wp.vec3i(node - inward, a, b)
        if axis == 1:
            plane, inner, ghost = wp.vec3i(a, node, b), wp.vec3i(a, node + inward, b), wp.vec3i(a, node - inward, b)
        if axis == 2:
            plane, inner, ghost = wp.vec3i(a, b, node), wp.vec3i(a, b, node + inward), wp.vec3i(a, b, node - inward)
        sign, twice = real(1.0), real(0.0)
        if held != 0:
            sign, twice = -sign, real(2.0) * theta
        mp, mi, mg = (grid[MASS, plane[0], plane[1], plane[2]], grid[MASS, inner[0], inner[1], inner[2]],
                      grid[MASS, ghost[0], ghost[1], ghost[2]])
        total = grid[HEAT, inner[0], inner[1], inner[2]] + sign * grid[HEAT, ghost[0], ghost[1], ghost[2]] + twice * mg
        grid[HEAT, inner[0], inner[1], inner[2]] = total
        grid[HEAT, ghost[0], ghost[1], ghost[2]] = sign * total + twice * (mi + mg)
        middle = grid[HEAT, plane[0], plane[1], plane[2]]
        grid[HEAT, plane[0], plane[1], plane[2]] = middle + sign * middle + twice * mp
        gain = grid[POWER, inner[0], inner[1], inner[2]] + sign * grid[POWER, ghost[0], ghost[1], ghost[2]]
        grid[POWER, inner[0], inner[1], inner[2]] = gain
        grid[POWER, ghost[0], ghost[1], ghost[2]] = sign * gain
        middle = grid[POWER, plane[0], plane[1], plane[2]]
        grid[POWER, plane[0], plane[1], plane[2]] = middle + sign * middle
        both = mi + mg
        grid[MASS, plane[0], plane[1], plane[2]] = mp + mp
        grid[MASS, inner[0], inner[1], inner[2]] = both
        grid[MASS, ghost[0], ghost[1], ghost[2]] = both

    @wp.kernel(module="unique", enable_backward=False)
    def grid_update(grid: wp.array4d(dtype=real), dt: real):
        i, j, k = wp.tid()
        m = grid[MASS, i, j, k]
        if m > real(0.0):
            warm(grid, i, j, k, real(1.0) / m, dt)

    @wp.kernel(module="unique", enable_backward=False)
    def g2p(grid: wp.array4d(dtype=real), X: wp.array(dtype=vec3), inv_dx: real,
            theta: wp.array(dtype=real), grad: wp.array(dtype=vec3)):
        p = wp.tid()
        n, f = locate(X[p], inv_dx)
        gain, slope = gather_heat(grid, n, f, inv_dx)
        theta[p] = theta[p] + gain
        grad[p] = slope

    return SimpleNamespace(real=real, vec3=vec3, p2g=p2g, wall=wall, grid_update=grid_update, g2p=g2p)


class ThermalMPM:
    """Heat conduction in a body at rest.

    `x` and `volume` describe the particles, `material` is a `Conductor` or any other material with a conductivity.
    `temperature` is the initial field in kelvin and `source` the heating in W/m3, each one value or one per particle.

    `walls` lists planes as (axis, coordinate, side, temperature), with side +1 when the body has the larger
    coordinates. A temperature of None means insulated. All other surfaces are insulated too, but a plane is more accurate.
    Where two held walls meet, the edge takes the value of the later one.

    `before` is the temperature that the held walls had until t = 0. Particles only get increments, so a wall that jumps
    at the start has to pass its jump on once. Leave it out when the initial field already matches the walls.
    """

    def __init__(self, x, volume, material, dx, dt, domain, temperature=None, source=0.0, walls=(), before=None,
                 device=None, precision="fp64"):
        if not getattr(material, "thermal", False) or not material.conductivity > 0:
            raise ValueError("The material needs a conductivity")
        self.material, self.dx, self.dt = material, float(dx), float(dt)
        if not 0 < self.dt <= longest_step(material, self.dx) * (1 + 1e-12):
            raise ValueError(f"Require 0 < dt <= {longest_step(material, self.dx):.6g} s")
        self.x, self.n = np.array(x, dtype=np.float64), len(x)
        self.grid_shape = tuple(int(np.ceil(s / dx - 1e-9)) + 1 for s in domain)
        pos = self.x / self.dx
        if not ((pos >= 1) & (pos <= np.array(self.grid_shape) - 2)).all():
            raise ValueError("Particles must be one cell away from every face of the grid")

        def field(value):
            a = np.broadcast_to(np.asarray(value, dtype=np.float64), (self.n,))
            if not np.isfinite(a).all():
                raise ValueError("Non-finite particle input")
            return a
        self.volume, source = field(volume).copy(), field(source)
        start = field(material.T_ref if temperature is None else temperature)
        if (self.volume <= 0).any() or (start <= 0).any():
            raise ValueError("Volumes and temperatures must be positive")
        self.walls = []
        for axis, at, side, value in walls:
            node = round(at / dx)
            if axis not in (0, 1, 2) or side not in (1, -1) or abs(node * dx - at) > 1e-6 * dx or not 1 <= node < self.grid_shape[axis] - 1:
                raise ValueError("A wall needs side 1 or -1 and must lie on an inner grid plane")
            if (side * (self.x[:, axis] - at) <= 0).any():
                raise ValueError("Particles on the wrong side of a wall")
            if any(other == axis and abs(node - n) < 3 for other, n, *_ in self.walls):
                raise ValueError("Two walls on one axis must be at least 3 cells apart")
            if value is not None and not (np.isfinite(value) and value > 0):
                raise ValueError("Wall temperatures must be positive")
            self.walls.append((axis, node, side, value))

        if before is not None and not (np.isfinite(before) and before > 0):
            raise ValueError("`before` must be a positive temperature in kelvin")

        self.precision, self.device = precision, wp.get_device(device)
        k = self.k = thermal_kernels(precision)
        with wp.ScopedDevice(self.device):
            self.X = wp.array(self.x, dtype=k.vec3)
            self._volume = wp.array(self.volume, dtype=k.real)
            self.theta = wp.array(start - material.T_ref, dtype=k.real)
            self.source = wp.array(source / material.heat_capacity, dtype=k.real)
            self.grad = wp.zeros(self.n, dtype=k.vec3)
            self.grid = wp.zeros((3, *self.grid_shape), dtype=k.real)
        self.step_count, self._graph = 0, None
        if before is not None:
            self._pass_on_jump(float(before))
        self._step(0.0)                 # moves no heat, but gives the particles their first gradient

    def _pass_on_jump(self, before):
        """Raise the particles in the first cell at a held wall as if only the wall nodes had jumped.

        Behind a held wall the field goes on as in `wall`: the mean of the nodes on both sides is the value at the wall.
        The node in front counts, because where two walls meet, the other wall has already raised it.
        """
        jump = np.zeros(self.grid_shape)
        for axis, node, side, value in self.walls:
            if value is not None:
                layer = np.moveaxis(jump, axis, 0)
                layer[node] = value - before
                layer[node - side] = 2 * (value - before) - layer[node + side]
        self.grid.assign(np.stack([np.zeros_like(jump), np.zeros_like(jump), jump]))
        self._gather()

    def _gather(self):
        r = self.k.real
        wp.launch(self.k.g2p, self.n, device=self.device, inputs=[self.grid, self.X, r(1.0 / self.dx)], outputs=[self.theta, self.grad])

    def _step(self, dt):
        k, r, c = self.k, self.k.real, self.material
        self.grid.zero_()
        wp.launch(k.p2g, self.n, device=self.device, outputs=[self.grid],
                  inputs=[self.X, self._volume, self.theta, self.grad, self.source, r(c.rho), r(c.conductivity / c.heat_capacity), r(1.0 / self.dx)])
        for axis, node, side, value in self.walls:
            others = [n for d, n in enumerate(self.grid_shape) if d != axis]
            wp.launch(k.wall, others, device=self.device,
                      inputs=[self.grid, axis, node, side, int(value is not None), r((value or c.T_ref) - c.T_ref)])
        wp.launch(k.grid_update, self.grid_shape, device=self.device, inputs=[self.grid, r(dt)])
        self._gather()

    def advance(self, steps):
        """Take equal explicit steps. On a GPU the first call records them as a command graph."""
        if steps != int(steps) or steps < 0:
            raise ValueError("steps must be a whole number, 0 or more")
        if self.device.is_cuda and self._graph is None:
            for kernel in (self.k.p2g, self.k.wall, self.k.grid_update, self.k.g2p):
                wp.load_module(kernel.module, device=self.device)
            with wp.ScopedCapture(device=self.device) as capture:
                self._step(self.dt)
            self._graph = capture.graph
        for _ in range(int(steps)):
            if self._graph is not None:
                wp.capture_launch(self._graph)
            else:
                self._step(self.dt)
        self.step_count += int(steps)

    @property
    def time(self):
        return self.step_count * self.dt

    def temperature(self):
        """Particle temperatures in kelvin."""
        theta = self.theta.numpy().astype(np.float64)
        if not np.isfinite(theta).all():
            raise FloatingPointError("Non-finite particle temperature")
        return theta + self.material.T_ref

    def nodal(self):
        """Node temperatures in kelvin at the end of the last step. NaN where there is no material."""
        mass, theta, _ = self.grid.numpy().astype(np.float64)
        return np.where(mass > 0, theta + self.material.T_ref, np.nan)

    def heat(self):
        """Thermal energy above T_ref in joules."""
        c = self.material
        return float(c.rho * c.heat_capacity * np.sum(self.volume * (self.temperature() - c.T_ref)))
