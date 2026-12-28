# Quadratic B-spline MLS-MPM with APIC transfers, after Hu et al. (2018) and the
# Taichi mpm128 example (Apache-2.0). Rewritten for Warp in 3-D with SI units, a
# displacement-gradient formulation and selectable precision.
"""Explicit 3-D MPM with moving particles. The material laws are in `materials.py`.

Particles store the displacement u and H = F - I. Stress waves in metals have strains
near 1e-4 and displacements near 1e-6 m, so in FP32 the textbook variables x and F lose
most of their digits to the constant parts X and I. `form="F"` keeps x and F for comparison.
"""
from functools import lru_cache
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import warp as wp

from .grid import stencil
from .materials import numbers
from .team import Team


@wp.kernel
def take(source: wp.array(dtype=Any), index: wp.array(dtype=wp.int32), out: wp.array(dtype=Any)):
    i = wp.tid()
    out[i] = source[index[i]]


@wp.kernel
def first_slot(key: wp.array(dtype=wp.int32), start: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if i == 0 or key[i] != key[i - 1]:
        start[key[i]] = i


@wp.kernel
def rank_in_cell(key: wp.array(dtype=wp.int32), start: wp.array(dtype=wp.int32),
                 rank: wp.array(dtype=wp.int32)):
    i = wp.tid()
    rank[i] = i - start[key[i]]


@lru_cache(maxsize=None)
def kernels(precision, law, falls=False):
    """Build one set of kernels per precision and material law. `falls` adds gravity."""
    n = numbers(precision)
    real, vec3, mat33 = n.real, n.vec3, n.mat33
    Params, History, stress, update = law.Params, law.History, law.stress, law.update

    shape = stencil(precision)
    weights, base_node, locate = shape.weights, shape.base_node, shape.locate

    # The grid is stored by component: grid[0..2] momentum, then velocity, and grid[3] mass.
    # Threads that run together then write one component of neighbouring nodes, which share
    # cache lines. This matters for atomics far more than for reads.

    @wp.func
    def inside(x: vec3, inv_dx: real, low: vec3, high: vec3):
        """True if x is at least one cell from every face. False for NaN too, as every comparison with it fails.

        `low` and `high`, in cells, include an allowance for rounding, so that a particle exactly on the limit
        passes. The stencil itself still fits half a cell further out, so no index leaves the grid.
        `MechanicalMPM._outside` is the same test in NumPy.
        """
        pos = x * inv_dx
        return (pos[0] >= low[0] and pos[1] >= low[1] and pos[2] >= low[2]
                and pos[0] <= high[0] and pos[1] <= high[1] and pos[2] <= high[2])

    @wp.func
    def watch(x: vec3, vel: vec3, inv_dx: real, low: vec3, high: vec3, limit: real,
              status: wp.array(dtype=wp.int32)):
        """Report a particle whose position is off the grid or non-finite, or that is faster than `limit`.

        Several threads may report at once. On a GPU `atomic_max` is a true atomic operation. On a CPU it is
        a plain read and write, so there every thread needs a `status` of its own.
        """
        if not inside(x, inv_dx, low, high):
            wp.atomic_max(status, 0, 1)
        elif wp.max(wp.abs(vel[0]), wp.max(wp.abs(vel[1]), wp.abs(vel[2]))) > limit:
            wp.atomic_max(status, 1, 1)

    @wp.func
    def scatter(grid: wp.array4d(dtype=real), n: wp.vec3i, f: vec3, m: real, v: vec3, A: mat33):
        """Add mass m and momentum m v + A (offset - f) to the 27 nodes.

        The momentum is linear in the offset, so step through the stencil by adding columns of A
        instead of forming a matrix-vector product at every node.
        """
        wx, wy, wz = weights(f[0]), weights(f[1]), weights(f[2])
        ax = vec3(A[0, 0], A[1, 0], A[2, 0])
        ay = vec3(A[0, 1], A[1, 1], A[2, 1])
        az = vec3(A[0, 2], A[1, 2], A[2, 2])
        qa = m * v - A * f
        for a in range(3):
            qb = qa
            for b in range(3):
                wab = wx[a] * wy[b]
                qc = qb
                for c in range(3):
                    w = wab * wz[c]
                    i, j, k = n[0] + a, n[1] + b, n[2] + c
                    wp.atomic_add(grid, 0, i, j, k, w * qc[0])
                    wp.atomic_add(grid, 1, i, j, k, w * qc[1])
                    wp.atomic_add(grid, 2, i, j, k, w * qc[2])
                    wp.atomic_add(grid, 3, i, j, k, w * m)
                    qc = qc + az
                qb = qb + ay
            qa = qa + ax

    @wp.func
    def velocity(grid: wp.array4d(dtype=real), i: wp.int32, j: wp.int32, k: wp.int32):
        return vec3(grid[0, i, j, k], grid[1, i, j, k], grid[2, i, j, k])

    @wp.func
    def gather(grid: wp.array4d(dtype=real), n: wp.vec3i, f: vec3, inv_dx: real):
        """Velocity and velocity gradient at a particle."""
        wx, wy, wz = weights(f[0]), weights(f[1]), weights(f[2])
        # Sum along z, then y, then x. mx, my, mz are first moments about the middle node,
        # where the offsets are -1, 0, 1.
        vel, mx, my, mz = vec3(), vec3(), vec3(), vec3()
        for a in range(3):
            plane, plane_y, plane_z = vec3(), vec3(), vec3()
            for b in range(3):
                i, j, k = n[0] + a, n[1] + b, n[2]
                low = wz[0] * velocity(grid, i, j, k)
                high = wz[2] * velocity(grid, i, j, k + 2)
                row = wy[b] * (low + wz[1] * velocity(grid, i, j, k + 1) + high)
                plane = plane + row
                plane_z = plane_z + wy[b] * (high - low)
                if b == 0:
                    plane_y = plane_y - row
                if b == 2:
                    plane_y = plane_y + row
            plane = wx[a] * plane
            vel = vel + plane
            my = my + wx[a] * plane_y
            mz = mz + wx[a] * plane_z
            if a == 0:
                mx = mx - plane
            if a == 2:
                mx = mx + plane
        q, one = real(4.0) * inv_dx, real(1.0)
        mx = q * (mx - (f[0] - one) * vel)
        my = q * (my - (f[1] - one) * vel)
        mz = q * (mz - (f[2] - one) * vel)
        return vel, mat33(mx[0], my[0], mz[0], mx[1], my[1], mz[1], mx[2], my[2], mz[2])

    @wp.kernel(module="unique", enable_backward=False)
    def p2g(X: wp.array(dtype=vec3), u: wp.array(dtype=vec3), v: wp.array(dtype=vec3), C: wp.array(dtype=mat33),
            history: wp.array(dtype=History), volume: wp.array(dtype=real), q: Params,
            dt: real, dx: real, inv_dx: real, low: vec3, high: vec3, push: vec3, grid: wp.array4d(dtype=real),
            status: wp.array(dtype=wp.int32)):
        p = wp.tid()
        if not inside(X[p] + u[p], inv_dx, low, high):
            wp.atomic_max(status, 0, 1)
            return
        n, f = locate(X[p] + u[p], inv_dx)
        m = q.rho * volume[p]
        A = dx * (m * C[p] - (real(4.0) * dt * inv_dx * inv_dx * volume[p]) * stress(q, history[p]))
        if falls:
            scatter(grid, n, f, m, v[p] + push, A)      # before the walls act, so that they carry the weight
        else:
            scatter(grid, n, f, m, v[p], A)

    @wp.kernel(module="unique", enable_backward=False)
    def mirror(grid: wp.array4d(dtype=real), axis: wp.int32, node: wp.int32, inward: wp.int32):
        """Fold the grid sums at a symmetry plane, as if the mirror image had been scattered too."""
        c, a, b = wp.tid()
        plane, inner, ghost = wp.vec3i(node, a, b), wp.vec3i(node + inward, a, b), wp.vec3i(node - inward, a, b)
        if axis == 1:
            plane, inner, ghost = wp.vec3i(a, node, b), wp.vec3i(a, node + inward, b), wp.vec3i(a, node - inward, b)
        if axis == 2:
            plane, inner, ghost = wp.vec3i(a, b, node), wp.vec3i(a, b, node + inward), wp.vec3i(a, b, node - inward)
        sign = real(1.0)
        if c == axis:
            sign = -sign                    # only the normal momentum changes sign in the image
        total = grid[c, inner[0], inner[1], inner[2]] + sign * grid[c, ghost[0], ghost[1], ghost[2]]
        grid[c, inner[0], inner[1], inner[2]] = total
        grid[c, ghost[0], ghost[1], ghost[2]] = sign * total
        middle = grid[c, plane[0], plane[1], plane[2]]
        grid[c, plane[0], plane[1], plane[2]] = middle + sign * middle

    @wp.kernel(module="unique", enable_backward=False)
    def floor(grid: wp.array4d(dtype=real), axis: wp.int32, node: wp.int32, friction: real):
        """A rigid floor through the nodes `node` of `axis`, with the material above and Coulomb friction.

        Two conditions on the normal velocities stop everything that approaches: the plane node must not move down, and
        the sum of the nodes one cell above and below must not be negative. A particle at the height h (in cells, below
        1/2) then falls with at most h times the speed of the node above, so it cannot reach the floor in one step as long
        as no node moves by a whole cell. The sum must be checked apart from the plane: soil that rises above would
        otherwise hide soil that falls below.

        Each condition takes the smallest impulse that fulfils it, or none. For the pair it gives the normal velocities of
        `mirror`. N is the sum of these impulses. Only friction acts along the floor, with impulses in proportion to N. So a
        smooth floor leaves the velocities along it alone, and a light touch hardly changes them.
        """
        a, b = wp.tid()
        plane, inner, ghost = wp.vec3i(node, a, b), wp.vec3i(node + 1, a, b), wp.vec3i(node - 1, a, b)
        if axis == 1:
            plane, inner, ghost = wp.vec3i(a, node, b), wp.vec3i(a, node + 1, b), wp.vec3i(a, node - 1, b)
        if axis == 2:
            plane, inner, ghost = wp.vec3i(a, b, node), wp.vec3i(a, b, node + 1), wp.vec3i(a, b, node - 1)
        mp, mi, mg = (grid[3, plane[0], plane[1], plane[2]], grid[3, inner[0], inner[1], inner[2]],
                      grid[3, ghost[0], ghost[1], ghost[2]])
        up, down = grid[axis, inner[0], inner[1], inner[2]], grid[axis, ghost[0], ghost[1], ghost[2]]
        # `up` and `down` are references in Warp. These results are values, and stay when the grid changes.
        zero, pair, rise = real(0.0), mi + mg, up - down
        if mp <= zero or pair <= zero:
            return
        press = wp.max(zero, -grid[axis, plane[0], plane[1], plane[2]])     # impulse on the plane node
        close = wp.max(zero, -(up * mg + down * mi) / pair)                 # impulse on each node of the pair
        N = press + real(2.0) * close
        if N <= zero:
            return
        grid[axis, plane[0], plane[1], plane[2]] = grid[axis, plane[0], plane[1], plane[2]] + press
        if close > zero:                                                    # the velocities of the pair are now opposite
            grid[axis, inner[0], inner[1], inner[2]] = rise * mi / pair
            grid[axis, ghost[0], ghost[1], ghost[2]] = -rise * mg / pair
        if friction <= zero:
            return
        # The shape functions at the wall are 1/8, 3/4, 1/8. They give the slip there, with the pair taken as one body,
        # and spread the friction. This takes away the slip as far as it can, but never more.
        d, e = (axis + 1) % 3, (axis + 2) % 3
        s, r = real(0.75) / mp, real(0.25) / pair
        slip_d = s * grid[d, plane[0], plane[1], plane[2]] + r * (grid[d, inner[0], inner[1], inner[2]] + grid[d, ghost[0], ghost[1], ghost[2]])
        slip_e = s * grid[e, plane[0], plane[1], plane[2]] + r * (grid[e, inner[0], inner[1], inner[2]] + grid[e, ghost[0], ghost[1], ghost[2]])
        slip = wp.sqrt(slip_d * slip_d + slip_e * slip_e)
        f, even = zero, zero
        if slip > zero:
            f = -wp.min(slip / (real(0.75) * s + real(0.25) * r), friction * N) / slip
        # The share of the light ghost node is 1/8, more than its share of the mass. So friction may also pass up to that
        # much from the inner node to the ghost, until both move alike. The sum of the two stays.
        apart_d = (grid[d, inner[0], inner[1], inner[2]] * mg - grid[d, ghost[0], ghost[1], ghost[2]] * mi) / pair
        apart_e = (grid[e, inner[0], inner[1], inner[2]] * mg - grid[e, ghost[0], ghost[1], ghost[2]] * mi) / pair
        apart = wp.sqrt(apart_d * apart_d + apart_e * apart_e)
        if apart > zero:
            even = wp.min(real(1.0), real(0.125) * friction * N / apart)
        for c in range(2):
            i, j, k = d, f * slip_d, even * apart_d
            if c == 1:
                i, j, k = e, f * slip_e, even * apart_e
            grid[i, plane[0], plane[1], plane[2]] = grid[i, plane[0], plane[1], plane[2]] + real(0.75) * j
            grid[i, inner[0], inner[1], inner[2]] = grid[i, inner[0], inner[1], inner[2]] + r * mi * j - k
            grid[i, ghost[0], ghost[1], ghost[2]] = grid[i, ghost[0], ghost[1], ghost[2]] + r * mg * j + k

    @wp.kernel(module="unique", enable_backward=False)
    def clear(grid: wp.array4d(dtype=real)):
        c, i, j = wp.tid()
        for k in range(grid.shape[3]):      # an inner loop: a CPU launch computes its indices with divisions
            grid[c, i, j, k] = real(0.0)

    @wp.kernel(module="unique", enable_backward=False)
    def grid_velocity(grid: wp.array4d(dtype=real)):
        i, j, k = wp.tid()
        m = grid[3, i, j, k]
        if m > real(0.0):
            s = real(1.0) / m
            for d in range(3):
                grid[d, i, j, k] = grid[d, i, j, k] * s

    @wp.kernel(module="unique", enable_backward=False)
    def g2p(grid: wp.array4d(dtype=real), q: Params, dt: real, inv_dx: real, low: vec3, high: vec3,
            X: wp.array(dtype=vec3), u: wp.array(dtype=vec3), v: wp.array(dtype=vec3),
            C: wp.array(dtype=mat33), history: wp.array(dtype=History), limit: real, status: wp.array(dtype=wp.int32)):
        p = wp.tid()
        if not inside(X[p] + u[p], inv_dx, low, high):
            return                          # stays where it failed, for the error message
        n, f = locate(X[p] + u[p], inv_dx)
        vel, L = gather(grid, n, f, inv_dx)
        v[p] = vel
        C[p] = L
        u[p] = u[p] + dt * vel
        watch(X[p] + u[p], vel, inv_dx, low, high, limit, status)
        history[p] = update(q, L, history[p], dt)

    @wp.kernel(module="unique", enable_backward=False)
    def cell_key(X: wp.array(dtype=vec3), u: wp.array(dtype=vec3), inv_dx: real, low: vec3, high: vec3, grid: wp.array4d(dtype=real),
                 key: wp.array(dtype=wp.int32), index: wp.array(dtype=wp.int32), status: wp.array(dtype=wp.int32)):
        p = wp.tid()
        key[p] = 0
        index[p] = p
        if inside(X[p] + u[p], inv_dx, low, high):
            n = base_node((X[p] + u[p]) * inv_dx)
            key[p] = (n[0] * grid.shape[2] + n[1]) * grid.shape[3] + n[2]
        else:
            wp.atomic_max(status, 0, 1)

    return SimpleNamespace(real=real, vec3=vec3, mat33=mat33, p2g=p2g, mirror=mirror, floor=floor, clear=clear,
                           grid_velocity=grid_velocity, g2p=g2p, cell_key=cell_key, weights=weights, locate=locate,
                           scatter=scatter, gather=gather, inside=inside, watch=watch)


class MechanicalMPM:
    """Particles are given in a box [0, domain]. Keep them two cells away from its faces.

    A particle that comes within one cell of a face, or whose position becomes non-finite, is frozen and no
    longer touches the grid. `advance` raises an ArithmeticError for it at the end of the call, or before the
    next sort. Other particles have moved on by then, so discard the solver. `state` also checks all other fields.

    `material` supplies stress and history, see `materials.py`. Materials with a temperature need `ThermoMechanicalMPM`.
    `form="F"` keeps x and F instead of u and H = F - I. Only `Elastic` offers it.

    `mirrors` lists symmetry planes as (axis, coordinate, side), with side +1 when the material
    lies above the plane. Coordinates must fall on grid nodes. A plane acts as a frictionless
    wall that the material cannot leave.

    `gravity` is an acceleration vector. A slope is a level floor with a tilted `gravity`. `floor` is a rigid plane
    (axis, coordinate, friction coefficient) with the material above it. Unlike a mirror it has friction, and the
    material can lift off. `history` gives start values of history variables by name, for example the stress in soil
    at rest, see `DruckerPrager.at_rest`.

    `sort_every` controls the particle order in memory: None never sorts, 0 sorts once at the
    start, n > 0 also re-sorts every n steps. It changes speed, not results. On a GPU the grid
    layout used here is slow for unsorted particles.

    `threads` > 1 runs the same kernels on several CPU threads. Warp itself uses one. The grid is
    cut into tiles of four colours. Tiles of one colour scatter at the same time and never reach
    the same node. This is essential, because Warp's `atomic_add` is a plain addition on a CPU: two
    threads at one node can lose mass. Particles are kept sorted by colour, tile and cell,
    and every thread keeps its own share of them, in memory that it touched first. The next sort is
    planned from the speeds at the last one. If a particle gets faster than the plan allows, the team stops
    after that step and sorts at once, so no particle ever scatters more than one cell outside its tile.
    """

    thermal = False     # takes materials with a temperature
    channels = 4        # grid values per node
    tile = (4, 4, 10**9)    # cells: columns along z. Two colours per cut axis need 4 or more: the stencil
                            # reaches 2 cells further, which leaves a drift of one cell

    def __init__(self, x, volume, velocity, material, dx, dt, domain,
                 device=None, precision="fp64", form="H", sort_every=0, threads=1, mirrors=(),
                 gravity=(0.0, 0.0, 0.0), floor=None, history=None):
        if sort_every is not None:
            if sort_every != int(sort_every) or sort_every < 0:
                raise ValueError("sort_every must be None, 0 or a positive whole number")
            sort_every = int(sort_every)
        self.sort_every, self.threads = sort_every, int(threads)
        self.material, self.dx, self.dt = material, float(dx), float(dt)
        self.precision, self.form = precision, form
        self.device = wp.get_device(device)
        if material.thermal != self.thermal:
            raise ValueError(f"{type(material).__name__} needs {'Thermo' * material.thermal}MechanicalMPM")
        if form not in material.forms:
            raise ValueError(f"{type(material).__name__} has no form {form!r}")
        self.gravity = np.array(gravity, dtype=np.float64)
        if self.gravity.shape != (3,) or not np.isfinite(self.gravity).all():
            raise ValueError("gravity needs three numbers")
        self.k = self._make_kernels(material.law(precision, form))
        self.params = material.params(precision, form)
        if self.threads < 1 or (self.threads > 1 and (self.device.is_cuda or sort_every is None)):
            raise ValueError("Several threads need the CPU device and sorted particles")
        x = np.asarray(x)
        given = np.finfo(x.dtype if x.dtype.kind == "f" else np.float64).eps      # precision of the input positions
        x = x.astype(np.float64)
        velocity = np.broadcast_to(np.asarray(velocity, dtype=np.float64), x.shape)
        self.x0, self.n = x.copy(), len(x)
        self.volume0 = np.broadcast_to(np.asarray(volume, dtype=np.float64), (self.n,)).copy()
        self.grid_shape = tuple(int(math.ceil(s / dx - 1e-9)) + 1 for s in domain)
        self.mirrors = [(int(axis), round(at / dx), int(side)) for axis, at, side in mirrors]
        for (axis, node, side), (_, at, _) in zip(self.mirrors, mirrors):
            if side not in (1, -1) or abs(node * dx - at) > 1e-6 * dx or not 1 <= node < self.grid_shape[axis] - 1:
                raise ValueError("A mirror needs side 1 or -1 and must lie on an inner grid plane")
            if (side * (x[:, axis] - at) <= 0).any():
                raise ValueError("Particles on the wrong side of a mirror")
        for i, (axis, node, _) in enumerate(self.mirrors):
            if any(other == axis and abs(node - at) < 3 for other, at, _ in self.mirrors[:i]):
                raise ValueError("Two mirrors on one axis must be at least 3 cells apart")
        self.floor = None
        if floor is not None:
            axis, at, friction = floor
            node = round(at / dx)
            if axis not in (0, 1, 2) or abs(node * dx - at) > 1e-6 * dx or not 1 <= node < self.grid_shape[axis] - 1 or not friction >= 0:
                raise ValueError("The floor must lie on an inner grid plane and needs a friction coefficient, 0 or more")
            if (x[:, axis] <= at).any():
                raise ValueError("Particles below the floor")
            if any(other == axis and abs(node - n) < 3 for other, n, _ in self.mirrors):
                raise ValueError("Floor and mirror on one axis must be at least 3 cells apart")
            self.floor = (int(axis), node, float(friction))
        speed = np.sqrt((velocity**2).sum(axis=1)).max(initial=0.0)
        self.courant = self.dt * (material.wave_speed + speed) / self.dx
        if not 0 < self.courant <= 0.5:
            raise ValueError(f"Courant number {self.courant:.3f} is outside (0, 0.5]")
        if (self.volume0 <= 0).any():
            raise ValueError("Particle volumes must be positive")
        k = self.k
        npreal = np.float64 if precision == "fp64" else np.float32
        # Rounding of a position in cells, axis by axis. The input is judged by its own precision. The kernels
        # need room for that and for their own few operations.
        nodes = np.array(self.grid_shape)
        room = np.minimum(0.125, 4 * max(given, np.finfo(float).eps) * nodes)
        slack = np.minimum(0.25, 8 * max(given, np.finfo(npreal).eps) * nodes)
        self._low, self._high = (1 - slack).astype(npreal), (nodes - 2 + slack).astype(npreal)
        pos = x / self.dx
        if not ((pos >= 1 - room) & (pos <= nodes - 2 + room)).all():
            raise ArithmeticError("Particle outside the safe part of the grid")
        with wp.ScopedDevice(self.device):
            fixed, moving = (x, np.zeros_like(x)) if form == "H" else (np.zeros_like(x), x)
            self.X = wp.array(fixed.astype(npreal), dtype=k.vec3)
            self.u = wp.array(moving.astype(npreal), dtype=k.vec3)
            self.v = wp.array(velocity.astype(npreal), dtype=k.vec3)
            self.C = wp.zeros(self.n, dtype=k.mat33)
            self.history = wp.zeros(self.n, dtype=material.law(precision, form).History)
            start = self.history.numpy()
            if form == "F":
                start["H"] = np.eye(3)
            for name, values in (history or {}).items():
                if form == "F" or name not in start.dtype.names:
                    raise ValueError(f"No start values possible for {name!r}")
                start[name] = values
            self.history.assign(start)
            self.volume = wp.array(self.volume0.astype(npreal), dtype=k.real)
            self.grid = wp.zeros((self.channels, *self.grid_shape), dtype=k.real)
            self.origin = wp.array(np.arange(self.n), dtype=wp.int32)    # input index of each slot
            # [a particle failed, a particle is too fast], one row per CPU thread, so that no two threads write to one place
            self.status = wp.zeros((self.threads, 2), dtype=wp.int32)
            self._reports = [self.status[t] for t in range(self.threads)]
        self.step_count = self.sort_count = 0
        self._limit = math.inf                              # speed that the present tiles allow, set by `_schedule`
        self._graph = None
        self._team = Team(self.threads) if self.threads > 1 else None
        self._make_state()
        if sort_every is not None:
            self.sort()

    def _make_kernels(self, law):
        return kernels(self.precision, law, bool(self.gravity.any()))

    def _make_state(self):
        """Hook for solvers with more particle data."""

    def _outside(self):
        """Mask of particles that the kernels refuse, by the same arithmetic as `inside`."""
        real = np.float64 if self.precision == "fp64" else np.float32
        pos = (self.X.numpy() + self.u.numpy()) * real(1.0 / self.dx)
        return ~((pos >= self._low) & (pos <= self._high)).all(axis=1)

    def drop_mirror(self, axis):
        """Take away the symmetry planes normal to `axis`, for example a wall after the rebound."""
        self.mirrors = [plane for plane in self.mirrors if plane[0] != axis]
        self._graph = None
        if self._team:
            self._record()          # the tiles stay, and with them the date of the next sort

    @property
    def time(self):
        return self.step_count * self.dt

    # Per-particle arrays, in the order the launchers below expect. All are reordered by `sort`.
    names = ("X", "u", "v", "C", "history", "volume", "origin")

    @property
    def fields(self):
        return tuple(getattr(self, name) for name in self.names)

    def _p2g(self, fields, thread=0, **options):
        k, r = self.k, self.k.real
        X, u, v, C, history, volume, _ = fields
        return wp.launch(k.p2g, len(X), device=self.device, outputs=[self.grid, self._reports[thread]], **options,
                         inputs=[X, u, v, C, history, volume, self.params, r(self.dt), r(self.dx), r(1.0 / self.dx),
                                 k.vec3(*self._low), k.vec3(*self._high), k.vec3(*(self.dt * self.gravity))])

    def _fold(self, grid, axis, node, side, **options):
        others = [n for d, n in enumerate(grid.shape[1:]) if d != axis]
        return wp.launch(self.k.mirror, (self.channels, *others), device=self.device,
                         inputs=[grid, axis, node, side], **options)

    def _rub(self, grid, axis, node, friction, **options):
        others = [n for d, n in enumerate(grid.shape[1:]) if d != axis]
        return wp.launch(self.k.floor, others, device=self.device,
                         inputs=[grid, axis, node, self.k.real(friction)], **options)

    def _update_grid(self, grid, **options):
        return wp.launch(self.k.grid_velocity, grid.shape[1:], device=self.device, inputs=[grid], **options)

    def _g2p(self, fields, thread=0, **options):
        k, r = self.k, self.k.real
        X, u, v, C, history, _, _ = fields
        return wp.launch(k.g2p, len(X), device=self.device, **options,
                         outputs=[u, v, C, history, r(self._limit), self._reports[thread]],
                         inputs=[self.grid, self.params, r(self.dt), r(1.0 / self.dx), k.vec3(*self._low), k.vec3(*self._high), X])

    def _step(self):
        self.grid.zero_()
        self._p2g(self.fields)
        for plane in self.mirrors:
            self._fold(self.grid, *plane)
        if self.floor:
            self._rub(self.grid, *self.floor)
        self._update_grid(self.grid)
        self._g2p(self.fields)

    def _tile(self, cells):
        """Cut the occupied cells into coloured tiles. Returns the place of every cell in the new order.

        A tile is at least four cells wide, so stencils of two tiles of one colour stay apart
        even after their particles drift by one cell.
        """
        counts = np.bincount(cells, minlength=math.prod(self.grid_shape)).reshape(self.grid_shape)
        axes, bounds = [], []
        for d in range(3):
            used = np.flatnonzero(counts.any(axis=tuple(e for e in range(3) if e != d)))
            first, last = used[0], used[-1] + 1
            edges = np.rint(np.linspace(first, last, max(1, (last - first) // self.tile[d]) + 1)).astype(int)
            axes.append(np.clip(np.searchsorted(edges, np.arange(counts.shape[d]), "right") - 1, 0, len(edges) - 2))
            bounds.append(edges)
        shape = [len(e) - 1 for e in bounds]
        i, j, k = np.ix_(*axes)
        colour = 4 * (i % 2) + 2 * (j % 2) + k % 2
        label = (colour * math.prod(shape) + (i * shape[1] + j) * shape[2] + k).ravel()
        order = np.argsort(label, kind="stable")
        place = np.empty(len(order), dtype=np.int32)
        place[order] = np.arange(len(order), dtype=np.int32)
        sizes = np.bincount(label, weights=counts.ravel()).astype(int)
        tiles = np.flatnonzero(sizes)
        self._tile_sizes = sizes[tiles]
        self._share(tiles // math.prod(shape))
        return place

    def _share(self, colours):
        """Particle ranges [colour][thread]: cut between tiles to scatter, exactly equal to gather."""
        ends = np.concatenate([[0], np.cumsum(self._tile_sizes)])
        self._scatter_shares, self._shares = [], []
        for c in np.unique(colours):
            own = np.flatnonzero(colours == c)
            stops = ends[own[0]:own[-1] + 2]
            aims = np.linspace(stops[0], stops[-1], self.threads + 1).astype(int)
            cuts = stops[np.abs(stops[:, None] - aims).argmin(axis=0)]
            for shares, at in ((self._scatter_shares, cuts), (self._shares, aims)):
                shares.append([(int(a), int(b)) for a, b in zip(at, at[1:])])

    def _schedule(self):
        """Set the date of the next sort and the speed limit until then. Only valid for freshly cut tiles.

        Sort again before the fastest particle can cross half a cell at its present speed. No particle
        may be faster than one that crosses a full cell by then, less a margin for rounding.
        """
        fastest = float(np.abs(self.v.numpy()).max())
        steps = int(np.clip(0.5 * self.dx / max(fastest * self.dt, 1e-300), 1, 1000))
        self._sort_at, self._limit = self.step_count + steps, 0.95 * self.dx / (steps * self.dt)

    def _record(self):
        """Record one step as stages of launches that may run at the same time."""
        def part(a, b):
            return tuple(f[a:b] for f in self.fields)

        def cuts(size):
            at = np.linspace(0, size, min(size, self.threads) + 1).astype(int)
            return [slice(int(a), int(b)) for a, b in zip(at, at[1:])]

        slabs = [self.grid[:, s] for s in cuts(self.grid_shape[0])]
        strips = [self.grid[:, :, s] for s in cuts(self.grid_shape[1])]     # to fold at a plane x = constant
        scatter = [[[self._p2g(part(a, b), t, record_cmd=True)] if b > a else [] for t, (a, b) in enumerate(colour)]
                   for colour in self._scatter_shares]
        gather = [[self._g2p(part(a, b), t, record_cmd=True) for a, b in own if b > a]
                  for t, own in enumerate(zip(*self._shares))]
        self._plan = self._team.plan([
            [[wp.launch(self.k.clear, g.shape[:3], device=self.device, inputs=[g], record_cmd=True)] for g in slabs],
            *scatter, *(
                [[self._fold(g, *plane, record_cmd=True)] for g in (slabs if plane[0] else strips)] for plane in self.mirrors),
            *([[[self._rub(g, *self.floor, record_cmd=True)] for g in (slabs if self.floor[0] else strips)]] if self.floor else []),
            [[self._update_grid(g, record_cmd=True)] for g in slabs], gather])

    def _check(self, since):
        """Raise if a kernel met a particle that it could not handle."""
        if not self.status.numpy()[:, 0].any():
            return
        bad = np.flatnonzero(self._outside())
        who = f"{len(bad)} particle(s), first input index {self.origin.numpy()[bad].min()}," if len(bad) else "A particle"
        raise ArithmeticError(f"{who} left the safe part of the grid or became non-finite "
                              f"between steps {since} and {self.step_count}")

    def advance(self, steps, graph=False):
        if steps != int(steps) or steps < 0:
            raise ValueError("steps must be a whole number, 0 or more")
        steps = int(steps)
        while steps > 0:
            n = steps
            if self.sort_every:
                n = min(n, self.sort_every - self.step_count % self.sort_every)
            if self._team:
                n = min(n, self._sort_at - self.step_count)
            before = self.step_count
            self._advance(n, graph)
            self._check(before)
            steps -= self.step_count - before
            if (self.sort_every and self.step_count % self.sort_every == 0) \
                    or (self._team and (self.step_count == self._sort_at or self.status.numpy()[:, 1].any())):
                self.sort()

    def _advance(self, steps, graph):
        if graph:
            if not self.device.is_cuda:
                raise ValueError("Graph replay requires a CUDA device")
            if self._graph is None:
                for kernel in (self.k.p2g, self.k.mirror, self.k.floor, self.k.grid_velocity, self.k.g2p):
                    wp.load_module(kernel.module, device=self.device)
                with wp.ScopedCapture(device=self.device) as capture:
                    self._step()
                self._graph = capture.graph
            for _ in range(steps):
                wp.capture_launch(self._graph)
        elif self._team:
            steps = self._team.run(self._plan, steps, self.status)      # stops early when a particle is too fast
        else:
            for _ in range(steps):
                self._step()
        self.step_count += steps

    def sort(self, spread=None):
        """Reorder particles in memory by the cell that holds their stencil base node.

        spread=False puts all particles of a cell side by side. Threads that run in lockstep
        then add to the same nodes and wait for each other. spread=True takes the first
        particle of every cell, then the second of every cell, and so on: still local in
        memory, but lockstep threads write to different nodes. Default: spread on a GPU only.

        On one thread or a GPU arrays are rewritten in place, which keeps a recorded graph valid. `state` still
        returns particles in their input order.
        """
        spread = self.device.is_cuda if spread is None else spread
        if spread and self._team:
            raise ValueError("CPU threads need particles packed by cell")
        nx, ny, nz = self.grid_shape
        with wp.ScopedDevice(self.device):
            key, index = (wp.empty(2 * self.n, dtype=wp.int32) for _ in range(2))   # radix sort scratch
            wp.launch(self.k.cell_key, self.n, inputs=[self.X, self.u, self.k.real(1.0 / self.dx), self.k.vec3(*self._low), self.k.vec3(*self._high), self.grid],
                      outputs=[key, index, self._reports[0]])
            self._check(self.step_count)
            self.sort_count += 1
            if self._team:
                cells = key.numpy()[:self.n]            # a view: this renumbers the keys in place
                cells[:] = self._tile(cells)[cells]
            wp.utils.radix_sort_pairs(key, index, self.n)
            if spread:                          # radix sort is stable, so cells stay ordered within a rank
                start, rank = wp.empty(nx * ny * nz, dtype=wp.int32), wp.empty(2 * self.n, dtype=wp.int32)
                wp.launch(first_slot, self.n, inputs=[key], outputs=[start])
                wp.launch(rank_in_cell, self.n, inputs=[key, start], outputs=[rank])
                wp.utils.radix_sort_pairs(rank, index, self.n)
            if self._team:
                self._move(index)
            else:
                for a in self.fields:
                    out = wp.empty_like(a)
                    wp.launch(take, self.n, inputs=[a, index], outputs=[out])
                    wp.copy(a, out)

    def _move(self, index):
        """Reorder with the team and keep the new arrays.

        On machines with several memory domains a page belongs to the thread that writes it first.
        """
        new = [wp.empty_like(a) for a in self.fields]
        self._team.run(self._team.plan([[
            [wp.launch(take, b - a, inputs=[old, index[a:b]], outputs=[out[a:b]], device=self.device, record_cmd=True)
             for a, b in own if b > a for old, out in zip(self.fields, new)]
            for own in zip(*self._shares)]]))
        for name, old, out in zip(self.names, self.fields, new):
            setattr(self, name, out)
        self.grid = wp.empty_like(self.grid)            # its first use in a step is `clear`
        self.status.zero_()
        self._schedule()
        self._record()

    def state(self):
        """Checked host copies in FP64: position, velocity, affine matrix C, then the history variables of the
        material in their order. For `Elastic` that is H = F - I."""
        if self._outside().any():
            raise ArithmeticError("Particle outside the safe part of the grid")
        back = np.argsort(self.origin.numpy())
        x, v, C = (a.numpy()[back].astype(np.float64) for a in (self.u, self.v, self.C))
        raw = self.history.numpy()[back]
        history = [raw[name].astype(np.float64) for name in raw.dtype.names]
        if self.form == "H":
            x += self.x0
        else:
            history[0] -= np.eye(3)
        if not all(np.isfinite(a).all() for a in (v, C, *history)):
            raise FloatingPointError("Non-finite particle state")
        if (self.material.jacobian(*history) <= 0).any():
            raise ArithmeticError("Inverted particle")
        return x, v, C, *history

    def cauchy(self, *history):
        """Cauchy stress from the history variables that `state` returns."""
        return self.material.cauchy(*history)

    def balance(self, state=None):
        """Totals of mass, momentum, angular momentum (about the origin) and energy."""
        x, v, C, *history = state or self.state()
        m = self.material.rho * self.volume0
        out = dict(self._motion(x, v, C, m), elastic=float(np.sum(self.volume0 * self.material.energy(*history))))
        if self.gravity.any():
            out["potential"] = -float(np.sum(m * (x @ self.gravity)))
        return out

    def _motion(self, x, v, C, m):
        inertia = self.dx**2 / 4            # quadratic B-spline APIC
        spin = np.stack([C[:, 2, 1] - C[:, 1, 2], C[:, 0, 2] - C[:, 2, 0],
                         C[:, 1, 0] - C[:, 0, 1]], axis=1) * inertia
        return dict(mass=m.sum(), momentum=(m[:, None] * v).sum(axis=0),
                    angular=(m[:, None] * (np.cross(x, v) + spin)).sum(axis=0),
                    kinetic=0.5 * np.sum(m * ((v**2).sum(axis=1) + inertia * (C**2).sum(axis=(1, 2)))))
