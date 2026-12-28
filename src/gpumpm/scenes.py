"""Particle layouts shared by tests, examples and benchmarks."""
import math

import numpy as np

from .materials import Elastic

STEEL = Elastic(young=200e9, poisson=0.0, rho=7850.0)      # nu = 0 removes lateral stress, as in 1-D theory


def box(lower, upper, dx, per_axis=2):
    """Cell-centred lattice with `per_axis` particles per cell and direction."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    counts = np.rint((upper - lower) / dx * per_axis).astype(int)
    if (counts < 1).any() or not np.allclose(counts * dx / per_axis, upper - lower):
        raise ValueError("Box edges must be whole numbers of particle spacings")
    axes = [lo + (np.arange(n) + 0.5) * dx / per_axis for lo, n in zip(lower, counts)]
    x = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return x, (dx / per_axis) ** 3


def bar(length, width, dx, per_axis=2, pad=3):
    """Prismatic bar along x. Returns positions, particle volume, axial coordinate, domain."""
    origin = pad * dx
    x, volume = box([origin] * 3, [origin + length, origin + width, origin + width], dx, per_axis)
    domain = [length + 2 * origin, width + 2 * origin, width + 2 * origin]
    return x, volume, x[:, 0] - origin, domain


def spheres(radius, gap, dx, per_axis=2, pad=4):
    """Two equal balls on a diagonal line, centres separated by 2 * radius + gap along x."""
    offset = 0.35 * radius                       # off-centre hit, so that the pair also spins
    lattice, volume = box([-radius] * 3, [radius] * 3, dx, per_axis)
    ball = lattice[(lattice**2).sum(axis=1) <= radius**2]
    margin = pad * dx + 1.2 * radius
    size = np.array([2 * margin + 4 * radius + gap, 2 * margin + 2 * radius + offset,
                     2 * margin + 2 * radius])
    size = np.ceil(size / dx) * dx
    mid = size / 2
    shift = np.array([radius + gap / 2, offset / 2, 0.0])
    x = np.concatenate([ball + mid - shift, ball + mid + shift])
    side = np.repeat([1.0, -1.0], len(ball))
    return x, volume, side, size


def stable_dt(material, dx, speed=0.0, courant=0.3):
    return courant * dx / (material.wave_speed + speed)


def whole_steps(total, dt):
    """Largest step not above dt that divides `total` evenly."""
    n = max(1, math.ceil(total / dt - 1e-9))
    return total / n, n


def quarter_cylinder(radius, length, spacing):
    """Quarter of a cylinder standing on x = 0 around the x axis, in y >= 0 and z >= 0.

    Particles sit on rings, so the outer surface is round and the total volume is exact.
    Returns positions, one volume per particle, the ring number and the layer number.
    """
    rings, layers = max(1, round(radius / spacing)), max(1, round(length / spacing))
    dr, dl = radius / rings, length / layers
    disc, volume, ring = [], [], []
    for i in range(rings):
        r, count = (i + 0.5) * dr, max(1, round((i + 0.5) * np.pi / 2))
        angle = (np.arange(count) + 0.5) * np.pi / 2 / count
        disc.append(np.stack([np.cos(angle), np.sin(angle)], axis=1) * r)
        volume += [np.pi / 2 * r * dr * dl / count] * count
        ring += [i] * count
    disc = np.concatenate(disc)
    x = np.concatenate([np.column_stack([np.full(len(disc), (j + 0.5) * dl), disc]) for j in range(layers)])
    return x, np.tile(volume, layers), np.tile(ring, layers), np.repeat(np.arange(layers), len(disc))
