"""Particle-grid shape functions, shared by all solvers."""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from .materials import numbers


@lru_cache(maxsize=None)
def stencil(precision):
    n = numbers(precision)
    real, vec3 = n.real, n.vec3

    @wp.func
    def weights(f: real):
        """Quadratic B-spline weights of three nodes, f in [0.5, 1.5) cells from the first."""
        a, b, c = real(1.5) - f, f - real(1.0), f - real(0.5)
        return vec3(real(0.5) * a * a, real(0.75) - b * b, real(0.5) * c * c)

    @wp.func
    def base_node(pos: vec3):
        half = real(0.5)
        return wp.vec3i(wp.int32(wp.floor(pos[0] - half)), wp.int32(wp.floor(pos[1] - half)),
                        wp.int32(wp.floor(pos[2] - half)))

    @wp.func
    def locate(x: vec3, inv_dx: real):
        """First node of the 3 x 3 x 3 stencil and the position from there, in cells."""
        pos = x * inv_dx
        n = base_node(pos)
        return n, pos - vec3(real(n[0]), real(n[1]), real(n[2]))

    return SimpleNamespace(weights=weights, base_node=base_node, locate=locate)
