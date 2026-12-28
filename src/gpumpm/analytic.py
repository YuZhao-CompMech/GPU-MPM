"""Closed-form references. Nothing here touches the solvers."""
import numpy as np


def slab(x, t, length, diffusivity, initial, wall, terms=400):
    """1-D slab, wall temperature at x = 0 from t = 0, insulated at x = length."""
    x = np.asarray(x, dtype=np.float64)
    n = np.arange(terms)
    beta = (2 * n + 1) * np.pi / (2 * length)
    modes = np.sin(np.multiply.outer(x, beta)) * np.exp(-diffusivity * beta**2 * t) / (2 * n + 1)
    return wall + (initial - wall) * 4 / np.pi * modes.sum(axis=-1)


def heated_square(x, y, side, source, conductivity, wall, terms=200):
    """Steady square with uniform volumetric heating and all sides at `wall`."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    odd = 2 * np.arange(terms) + 1
    a = 16 * source * side**2 / (conductivity * np.pi**4) / (
        np.multiply.outer(odd, odd) * (odd[:, None]**2 + odd[None, :]**2))
    sx = np.sin(np.multiply.outer(x, odd) * np.pi / side)
    sy = np.sin(np.multiply.outer(y, odd) * np.pi / side)
    return wall + np.einsum("...m,mn,...n->...", sx, a, sy)


def bar_mode(X, t, length, speed, v0, mode=1):
    """Free-free bar released with v = v0 cos(k X). Returns displacement, velocity, strain."""
    k = mode * np.pi / length
    w = k * speed
    return (v0 / w * np.cos(k * X) * np.sin(w * t), v0 * np.cos(k * X) * np.cos(w * t),
            -v0 * k / w * np.sin(k * X) * np.sin(w * t))


def struck_bar(X, t, length, striker, speed, v0):
    """Free-free bar whose first `striker` metres start at v0 and the rest at rest.

    Linear elasticity, for small strain. D'Alembert solution on the even periodic extension of the initial velocity.
    Returns velocity and axial strain. Equivalent to a striker hitting an incident bar of
    the same section and material until the reflected tension returns to the interface.
    """
    def v_init(s):
        s = np.mod(s, 2 * length)
        s = np.where(s > length, 2 * length - s, s)
        return np.where(s < striker, v0, 0.0)
    right, left = v_init(X - speed * t), v_init(X + speed * t)
    return 0.5 * (left + right), 0.5 * (left - right) / speed


def plastic_impact(metal, speed):
    """Plate hitting a rigid wall in uniaxial strain, rate-independent linear hardening, small strain.

    An elastic wave runs ahead and carries the stress at first yield (Hugoniot elastic limit).
    A slower plastic wave brings the material to rest. The impact must be fast enough to yield.
    """
    if metal.n != 1 or metal.c != 0 or np.isfinite(metal.T_melt):
        raise ValueError("Only for rate-independent linear hardening without softening")
    mu = metal.lame[1]
    fast = metal.wave_speed
    slow = np.sqrt((metal.bulk + 4 / 3 * mu * metal.b / (3 * mu + metal.b)) / metal.rho)
    yield_speed = fast * metal.a / (2 * mu)
    if speed < yield_speed:
        raise ValueError(f"No yielding below {yield_speed:.3g} m/s, so there is no plastic wave")
    limit = metal.rho * fast * yield_speed
    return dict(elastic_speed=fast, plastic_speed=slow, elastic_limit=limit,
                plateau=limit + metal.rho * slow * (speed - yield_speed))
