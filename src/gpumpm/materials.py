"""Constitutive laws. The solvers call them for every particle.

A material consists of
- a dataclass with its constants, derived from `Material`,
- a law, made by `law(precision, form)`, with four parts:
    `Params`   Warp struct of constants. `rho` is required. Filled from `constants()`
    `History`  Warp struct of what a particle remembers. All zeros at the start
    `stress(q, h)`          Kirchhoff stress of a particle with constants q and history h
    `update(q, L, h, dt)`   the history after a step with velocity gradient L
- `jacobian`, `cauchy` and `energy`, which do post-processing in NumPy. Their arguments are the history variables in
  the order of `History`, one row per particle.

A material with `thermal = True` runs in `ThermoMechanicalMPM`, all others in `MechanicalMPM`. A thermal history needs
`j`, the volume change J - 1, and as its last entry `theta`, the temperature above `T_ref`. The constants must include
`kappa`, conductivity / heat capacity.

`Conductor` is the exception: it has no law and serves only `ThermalMPM`, which does not move particles.

`Hooke` in `tests/test_mechanical.py` is a complete small example. Warp requires that each struct is made only once
per precision, hence the `lru_cache`. Copy a scalar out of a struct with `real(h.name)` if the code changes it later, because
`h.name` is a reference.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import warp as wp


@lru_cache(maxsize=None)
def numbers(precision):
    """Warp types and helper functions of one precision."""
    real = {"fp64": wp.float64, "fp32": wp.float32}[precision]
    vec3 = wp.types.vector(3, real)
    mat33 = wp.types.matrix((3, 3), real)

    @wp.func
    def log1p(x: real):
        # Kahan's identity, accurate for |x| far below machine epsilon.
        y = real(1.0) + x
        d = y - real(1.0)
        if d == real(0.0):
            return x
        return x * wp.log(y) / d

    @wp.func
    def deviator(s: mat33):
        return s - (wp.trace(s) / real(3.0)) * wp.identity(3, dtype=real)

    return SimpleNamespace(real=real, vec3=vec3, mat33=mat33, log1p=log1p, deviator=deviator)


@dataclass(frozen=True, eq=False)       # compared by identity, so that it can be a cache key
class Law:
    Params: Any
    History: Any
    stress: Callable
    update: Callable


@dataclass(frozen=True)
class Material:
    """Elastic constants and density, which every material has."""
    young: float
    poisson: float
    rho: float

    thermal = False
    forms = ("H",)              # see `MechanicalMPM`

    def __post_init__(self):
        if not (self.young > 0 and self.rho > 0 and -1 < self.poisson < 0.5):
            raise ValueError("Check Young's modulus, density and Poisson ratio")

    @property
    def lame(self):
        mu = self.young / (2 * (1 + self.poisson))
        return 2 * mu * self.poisson / (1 - 2 * self.poisson), mu

    @property
    def bulk(self):
        lam, mu = self.lame
        return lam + 2 * mu / 3

    @property
    def bar_speed(self):
        return math.sqrt(self.young / self.rho)

    @property
    def wave_speed(self):
        lam, mu = self.lame
        return math.sqrt((lam + 2 * mu) / self.rho)

    def params(self, precision, form="H"):
        """The constants as a Warp struct."""
        q, real = self.law(precision, form).Params(), numbers(precision).real
        for name, value in self.constants().items():
            setattr(q, name, real(value))
        return q


@dataclass(frozen=True)
class Conductor:
    """Heat conduction only, for `ThermalMPM`. SI units and kelvin."""
    rho: float
    heat_capacity: float                # J/(kg K)
    conductivity: float                 # W/(m K)
    T_ref: float = 293.15               # particles store the temperature above this one

    thermal = True

    def __post_init__(self):
        if not all(0 < v < math.inf for v in (self.rho, self.heat_capacity, self.conductivity, self.T_ref)):
            raise ValueError("Thermal constants must be positive")

    @property
    def diffusivity(self):
        return self.conductivity / (self.rho * self.heat_capacity)


# ---------------------------------------------------------------- elastic


@dataclass(frozen=True)
class Elastic(Material):
    """Compressible Neo-Hookean solid. History: H = F - I."""
    forms = ("H", "F")

    @staticmethod
    def law(precision, form="H"):
        return elastic_law(precision, form)

    def constants(self):
        lam, mu = self.lame
        return dict(rho=self.rho, lam=lam, mu=mu)

    def jacobian(self, H):
        return np.linalg.det(np.eye(3) + H)

    def cauchy(self, H):
        lam, mu = self.lame
        J = self.jacobian(H)
        tau = mu * (H + H.transpose(0, 2, 1) + H @ H.transpose(0, 2, 1))
        return (tau + lam * np.log(J)[:, None, None] * np.eye(3)) / J[:, None, None]

    def energy(self, H):
        """Per initial volume."""
        lam, mu = self.lame
        logJ = np.log(self.jacobian(H))
        # tr(F^T F) - 3 = 2 tr H + H:H
        return 0.5 * mu * (2 * np.trace(H, axis1=1, axis2=2) + (H**2).sum(axis=(1, 2)) - 2 * logJ) + 0.5 * lam * logJ**2


@lru_cache(maxsize=None)
def elastic_structs(precision):
    """One pair per precision for both forms: Warp cannot tell two structs with the same name and members apart."""
    real, mat33 = numbers(precision).real, numbers(precision).mat33

    @wp.struct
    class ElasticParams:
        rho: real
        lam: real
        mu: real

    @wp.struct
    class ElasticHistory:
        H: mat33

    return ElasticParams, ElasticHistory


@lru_cache(maxsize=None)
def elastic_law(precision, form):
    """With form "F" the history variable H holds F itself. Only for comparison, see `MechanicalMPM`."""
    n = numbers(precision)
    real, mat33, log1p = n.real, n.mat33, n.log1p
    small = {"H": True, "F": False}[form]
    ElasticParams, ElasticHistory = elastic_structs(precision)

    @wp.func
    def elastic_stress(q: ElasticParams, h: ElasticHistory):
        """mu (F F^T - I) + lam ln(J) I."""
        S = h.H
        eye = wp.identity(3, dtype=real)
        if small:
            minors = (S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0] + S[1, 1] * S[2, 2]
                      - S[1, 2] * S[2, 1] + S[0, 0] * S[2, 2] - S[0, 2] * S[2, 0])
            volumetric = wp.trace(S) + minors + wp.determinant(S)       # J - 1
            return q.mu * (S + wp.transpose(S) + S * wp.transpose(S)) + q.lam * log1p(volumetric) * eye
        return q.mu * (S * wp.transpose(S) - eye) + q.lam * wp.log(wp.determinant(S)) * eye

    @wp.func
    def elastic_update(q: ElasticParams, L: mat33, h: ElasticHistory, dt: real):
        """F_new = (I + dt L) F. The same line updates H = F - I with one extra term."""
        new = ElasticHistory()
        if small:
            new.H = h.H + dt * (L + L * h.H)
        else:
            new.H = h.H + dt * (L * h.H)
        return new

    return Law(ElasticParams, ElasticHistory, elastic_stress, elastic_update)


# ---------------------------------------------------------------- Johnson-Cook


@dataclass(frozen=True)
class JohnsonCook(Material):
    """Metal with flow stress (a + b ep^n) (1 + c ln(rate / rate0)) (1 - T*^m), T* = (T - T_ref) / (T_melt - T_ref).

    The rate factor is 1 below rate0. SI units and kelvin. Set b = c = 0 and T_melt = inf for
    perfect plasticity, n = 1 for linear hardening.

    Finite-strain J2 plasticity after Simo & Hughes, *Computational Inelasticity* (1998), box 9.1.
    History: E = b - I, where b is the volume-preserving elastic left Cauchy-Green tensor, j = J - 1, the plastic
    strain ep and theta = T - T_ref. Stress is  tau = mu dev(b) + kappa (ln J - 3 alpha theta) I  with the bulk
    modulus kappa. Like H = F - I in the elastic law, E and j stay accurate in FP32 when strains are small.
    Plastic work heats the particle that did it.
    """
    a: float
    b: float = 0.0
    n: float = 1.0
    c: float = 0.0
    m: float = 1.0
    rate0: float = 1.0
    T_ref: float = 293.0
    T_melt: float = float("inf")
    heat_capacity: float = 385.0        # J/(kg K)
    conductivity: float = 0.0           # W/(m K)
    expansion: float = 0.0              # linear, 1/K
    work_to_heat: float = 0.9           # Taylor-Quinney factor

    thermal = True

    def __post_init__(self):
        super().__post_init__()
        if not (self.a > 0 and self.b >= 0 and self.n > 0 and self.c >= 0 and self.m > 0 and self.rate0 > 0
                and self.T_melt > self.T_ref and self.heat_capacity > 0 and self.conductivity >= 0
                and 0 <= self.work_to_heat <= 1):
            raise ValueError("Check the plastic and thermal constants")

    @property
    def diffusivity(self):
        return self.conductivity / (self.rho * self.heat_capacity)

    def flow_stress(self, strain, rate, T):
        """Plain NumPy version, used as a reference in tests."""
        hot = np.clip((T - self.T_ref) / (self.T_melt - self.T_ref), 0.0, 1.0)
        return ((self.a + self.b * np.asarray(strain, float)**self.n)
                * (1 + self.c * np.log(np.maximum(np.asarray(rate, float) / self.rate0, 1.0))) * (1 - hot**self.m))

    @staticmethod
    def law(precision, form="H"):
        return johnson_cook_law(precision)

    def constants(self):
        return dict(rho=self.rho, mu=self.lame[1], bulk=self.bulk, a=self.a, b=self.b, n=self.n, c=self.c, m=self.m,
                    rate0=self.rate0, soften=1 / (self.T_melt - self.T_ref),
                    heating=self.work_to_heat / (self.rho * self.heat_capacity), swell=3 * self.expansion,
                    kappa=self.conductivity / self.heat_capacity)

    def jacobian(self, E, j, ep, theta):
        return 1 + j

    def cauchy(self, E, j, ep, theta):
        eye = np.eye(3)
        dev = E - np.trace(E, axis1=1, axis2=2)[:, None, None] / 3 * eye
        p = self.bulk * (np.log1p(j) - 3 * self.expansion * theta)
        return (self.lame[1] * dev + p[:, None, None] * eye) / (1 + j)[:, None, None]

    def energy(self, E, j, ep, theta):
        """Elastic part, per initial volume. Leaves out thermal expansion."""
        return 0.5 * self.lame[1] * np.trace(E, axis1=1, axis2=2) + 0.5 * self.bulk * np.log1p(j)**2


@lru_cache(maxsize=None)
def johnson_cook_law(precision):
    base = numbers(precision)
    real, mat33, log1p, deviator = base.real, base.mat33, base.log1p, base.deviator

    @wp.struct
    class JohnsonCookParams:
        rho: real
        mu: real
        bulk: real
        a: real
        b: real
        n: real
        c: real
        m: real
        rate0: real
        soften: real        # 1 / (T_melt - T_ref)
        heating: real       # Taylor-Quinney factor / (rho cp)
        swell: real         # 3 * expansion
        kappa: real         # conductivity / cp

    @wp.struct
    class JohnsonCookHistory:
        E: mat33            # b - I, volume-preserving elastic part
        j: real             # J - 1
        ep: real            # plastic strain
        theta: real         # T - T_ref

    @wp.func
    def flow(q: JohnsonCookParams, strain: real, rate: real, soft: real):
        """Flow stress and its derivatives with respect to plastic strain and strain rate."""
        zero, one = real(0.0), real(1.0)
        power, slope = zero, zero
        if q.b > zero and strain > zero:
            power = q.b * wp.pow(strain, q.n)
            slope = q.n * power / strain
        fast, dfast = one, zero
        if q.c > zero and rate > q.rate0:
            fast = one + q.c * wp.log(rate / q.rate0)
            dfast = q.c / rate
        return (q.a + power) * fast * soft, slope * fast * soft, (q.a + power) * dfast * soft

    @wp.func
    def plastic_strain(q: JohnsonCookParams, size: real, shear: real, old: real, theta: real, dt: real):
        """Plastic strain increment for a trial Mises stress `size`: solve size - shear d = flow(d)."""
        zero = real(0.0)
        hot = wp.clamp(theta * q.soften, zero, real(1.0))
        soft = real(1.0)
        if hot > zero:
            soft = soft - wp.pow(hot, q.m)
        now = q.a                                   # flow stress at rate zero. Calling `flow` here instead can make
        if q.b > zero and old > zero:               # the whole step 17 % slower on an H100
            now = now + q.b * wp.pow(old, q.n)
        now = now * soft
        if size <= now:
            return zero
        # Flow stress never falls as d grows, so the root is unique and lies in [low, high].
        low, high = zero, (size - now) / shear
        d = high
        for _ in range(50):
            stress, by_strain, by_rate = flow(q, old + d, d / dt, soft)
            gap = size - shear * d - stress
            if wp.abs(gap) <= tiny * size:
                break
            if gap > zero:
                low = d
            else:
                high = d
            new = d + gap / (shear + by_strain + by_rate / dt)
            if new < low or new > high:
                new = real(0.5) * (low + high)
            step = wp.abs(new - d)
            d = new
            if step <= tol * d:
                break
        return d

    # Stop when the residual is rounding noise, or when a Newton step is so small that the next
    # one, about its square, would not matter.
    tiny = float(np.finfo(np.float64 if precision == "fp64" else np.float32).eps)
    tiny, tol = real(8 * tiny), real({"fp64": 1e-8, "fp32": 1e-4}[precision])

    @wp.func
    def johnson_cook_update(q: JohnsonCookParams, L: mat33, h: JohnsonCookHistory, dt: real):
        E, theta = h.E, real(h.theta)
        one, third = real(1.0), real(1.0) / real(3.0)
        eye = wp.identity(3, dtype=real)
        A = dt * L
        minors = (A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0] + A[1, 1] * A[2, 2]
                  - A[1, 2] * A[2, 1] + A[0, 0] * A[2, 2] - A[0, 2] * A[2, 0])
        grow = wp.trace(A) + minors + wp.determinant(A)                 # relative volume change
        # (I + A)(I + E)(I + A)^T - I, then the factor (1 + grow)^(-2/3) removes the volume change.
        AE = A * E
        G = E + A + wp.transpose(A) + A * wp.transpose(A) + AE + wp.transpose(AE) + AE * wp.transpose(A)
        t = -real(2.0) * third * log1p(grow)
        shrink = t * (one + real(0.5) * t * (one + third * t * (one + real(0.25) * t)))     # exp(t) - 1
        G = G + shrink * (eye + G)
        e = deviator(G)
        size = q.mu * wp.sqrt(real(1.5) * wp.ddot(e, e))                # trial Mises stress
        shear = real(3.0) * q.mu * (one + third * wp.trace(G))
        d = plastic_strain(q, size, shear, h.ep, theta, dt)
        if d > real(0.0):
            left = size - shear * d
            e = (left / size) * e
            theta = theta + q.heating * left * d
        # det(b) = 1 fixes the trace once the deviator is known. Accurate to third order in e.
        new = JohnsonCookHistory()
        new.E = e + (wp.ddot(e, e) / real(6.0) - third * wp.determinant(e)) * eye
        new.j = h.j + grow + h.j * grow
        new.ep = h.ep + d
        new.theta = theta
        return new

    @wp.func
    def johnson_cook_stress(q: JohnsonCookParams, h: JohnsonCookHistory):
        return q.mu * deviator(h.E) + q.bulk * (log1p(h.j) - q.swell * h.theta) * wp.identity(3, dtype=real)

    return Law(JohnsonCookParams, JohnsonCookHistory, johnson_cook_stress, johnson_cook_update)


# Johnson & Cook (1985) constants as tabulated in Table 4 of Banerjee, "An evaluation of plastic
# flow stress models for the simulation of high-temperature and high-strain-rate deformation of
# metals" (2005). Elastic constants from Ma et al., arXiv:0708.3532. Thermal: handbook values.
COPPER = JohnsonCook(young=117e9, poisson=0.35, rho=8930.0, a=90e6, b=292e6, n=0.31, c=0.025, m=1.09, rate0=1.0,
                     T_ref=294.0, T_melt=1356.0, heat_capacity=385.0, conductivity=390.0, expansion=1.7e-5)


# ---------------------------------------------------------------- Drucker-Prager


@dataclass(frozen=True)
class DruckerPrager(Material):
    """Soil: elastic, perfectly plastic, with a shear strength that grows with pressure. Angles in degrees.

    Yield: tau + alpha p = k, with tau = sqrt(s:s / 2) and the mean stress p, tension positive. alpha and k follow from
    friction angle and cohesion so that the strength in plane strain is that of Mohr-Coulomb. The plastic volume change is
    beta times the plastic shear, with beta from the dilation angle. A mean tension above k / alpha pulls the soil apart:
    it keeps no shear stress, and stress returns only after the opened volume has closed again. Loose sand (c = 0) takes
    no tension at all.

    History: E = b - I of the volume-preserving elastic part as in `JohnsonCook`, the elastic volume strain v = ln Je, the
    volume strain `opened` in tension, `grown` by dilation, and the equivalent plastic strain ep. The total volume ratio
    is J = exp(v + opened + grown). Stress is  tau = mu dev(b) + kappa v I.

    Yield is checked with this Kirchhoff stress, the Cauchy stress times J. The friction angle is the same in both, because
    J cancels. Cohesion and tension limit of the Cauchy stress are the given ones divided by J. Cohesion is not lost when
    the soil opens.
    """
    friction: float
    cohesion: float = 0.0
    dilation: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not (0 <= self.friction < 90 and 0 <= self.dilation <= self.friction and self.cohesion >= 0
                and self.friction + self.cohesion > 0):
            raise ValueError("Check friction angle, dilation angle and cohesion")

    @property
    def cone(self):
        """alpha, beta, k. For plastic flow without strain along the third axis the stress there follows from beta."""
        wide = math.tan(math.radians(self.dilation))
        beta = 3 * wide / math.sqrt(9 + 12 * wide**2)
        sine, cosine = math.sin(math.radians(self.friction)), math.cos(math.radians(self.friction))
        scale = math.sqrt(1 - beta**2 / 3) + beta * sine / 3
        return sine / scale, beta, self.cohesion * cosine / scale

    @staticmethod
    def law(precision, form="H"):
        return drucker_prager_law(precision)

    def constants(self):
        alpha, beta, k = self.cone
        return dict(rho=self.rho, mu=self.lame[1], bulk=self.bulk, alpha=alpha, beta=beta, k=k,
                    tip=k / (alpha * self.bulk) if alpha else 0.0)

    def jacobian(self, E, v, opened, grown, ep):
        return np.exp(v + opened + grown)

    def cauchy(self, E, v, opened, grown, ep):
        eye = np.eye(3)
        dev = E - np.trace(E, axis1=1, axis2=2)[:, None, None] / 3 * eye
        tau = self.lame[1] * dev + self.bulk * v[:, None, None] * eye
        return tau / self.jacobian(E, v, opened, grown, ep)[:, None, None]

    def energy(self, E, v, opened, grown, ep):
        """Elastic part, per initial volume."""
        return 0.5 * self.lame[1] * np.trace(E, axis1=1, axis2=2) + 0.5 * self.bulk * v**2

    def at_rest(self, vertical, axis=2, ratio=None):
        """Start history for soil that lies at rest under the stress `vertical` (positive in compression, one value per
        particle). The horizontal stress is `ratio` times that, by default 1 - sin(friction).
        """
        ratio = 1 - math.sin(math.radians(self.friction)) if ratio is None else ratio
        vertical = np.asarray(vertical, float)
        if axis not in (0, 1, 2) or vertical.ndim != 1 or not (np.isfinite(vertical).all() and math.isfinite(ratio)):
            raise ValueError("at_rest needs an axis 0, 1 or 2 and one finite stress per particle")
        stress = -vertical[:, None, None] * np.diag([1.0 if d == axis else ratio for d in range(3)])
        mean = np.trace(stress, axis1=1, axis2=2) / 3
        s = stress - mean[:, None, None] * np.eye(3)
        alpha, _, k = self.cone
        if (np.sqrt(0.5 * (s**2).sum(axis=(1, 2))) + alpha * mean > k + 1e-9 * vertical).any():
            raise ValueError("The soil cannot rest under this stress. Try a horizontal stress closer to the vertical one")
        e, v = s / self.lame[1], mean / self.bulk
        E = e + ((e**2).sum(axis=(1, 2)) / 6 - np.linalg.det(e) / 3)[:, None, None] * np.eye(3)     # as in the law
        return dict(E=E, v=v, grown=-v)                 # so that J = 1: the given volume is the one under load


@lru_cache(maxsize=None)
def drucker_prager_law(precision):
    n = numbers(precision)
    real, mat33, log1p, deviator = n.real, n.mat33, n.log1p, n.deviator

    @wp.struct
    class DruckerPragerParams:
        rho: real
        mu: real
        bulk: real
        alpha: real
        beta: real
        k: real
        tip: real           # elastic volume strain at the tip of the cone

    @wp.struct
    class DruckerPragerHistory:
        E: mat33            # b - I, volume-preserving elastic part
        v: real             # elastic volume strain
        opened: real        # volume strain opened in tension
        grown: real         # volume strain by dilation
        ep: real            # equivalent plastic strain

    @wp.func
    def drucker_prager_update(q: DruckerPragerParams, L: mat33, h: DruckerPragerHistory, dt: real):
        zero, one, third = real(0.0), real(1.0), real(1.0) / real(3.0)
        eye = wp.identity(3, dtype=real)
        # Elastic trial, as in `johnson_cook_update`. Not shared, because that kernel is sensitive to small changes.
        A = dt * L
        minors = (A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0] + A[1, 1] * A[2, 2]
                  - A[1, 2] * A[2, 1] + A[0, 0] * A[2, 2] - A[0, 2] * A[2, 0])
        grow = log1p(wp.trace(A) + minors + wp.determinant(A))          # volume strain of the step
        AE = A * h.E
        G = h.E + A + wp.transpose(A) + A * wp.transpose(A) + AE + wp.transpose(AE) + AE * wp.transpose(A)
        t = -real(2.0) * third * grow
        shrink = t * (one + real(0.5) * t * (one + third * t * (one + real(0.25) * t)))     # exp(t) - 1
        G = G + shrink * (eye + G)
        e = deviator(G)
        size = q.mu * wp.sqrt(real(0.5) * wp.ddot(e, e))                # trial tau
        shear = q.mu * (one + third * wp.trace(G))
        v = h.v + h.opened + grow                                       # an opened gap closes first
        opened, d = zero, zero
        over = size + q.alpha * q.bulk * v - q.k
        if over > zero:
            d = over / (shear + q.bulk * q.alpha * q.beta)              # plastic shear, both sides are linear in it
            if shear * d < size:
                e = (one - shear * d / size) * e
                v = v - q.beta * d
            else:                                                       # beyond the tip of the cone
                d = size / shear
                e = zero * e
                opened = v - q.beta * d - q.tip
                v = q.tip
        new = DruckerPragerHistory()
        new.E = e + (wp.ddot(e, e) / real(6.0) - third * wp.determinant(e)) * eye       # det(b) = 1
        new.v = v
        new.opened = opened
        new.grown = h.grown + q.beta * d
        new.ep = h.ep + d / wp.sqrt(real(3.0))
        return new

    @wp.func
    def drucker_prager_stress(q: DruckerPragerParams, h: DruckerPragerHistory):
        return q.mu * deviator(h.E) + q.bulk * h.v * wp.identity(3, dtype=real)

    return Law(DruckerPragerParams, DruckerPragerHistory, drucker_prager_stress, drucker_prager_update)


# ---------------------------------------------------------------- one particle without a grid


@lru_cache(maxsize=None)
def point_kernel(precision, law):
    real, mat33 = numbers(precision).real, numbers(precision).mat33
    Params, History, stress, update = law.Params, law.History, law.stress, law.update

    @wp.kernel(module="unique", enable_backward=False)
    def point(q: Params, L: mat33, dt: real, steps: wp.int32, history: wp.array(dtype=History),
              tau: wp.array(dtype=mat33)):
        h = history[0]
        for _ in range(steps):
            h = update(q, L, h, dt)
        history[0] = h
        tau[0] = stress(q, h)
    return point


def material_point(material, L, time, steps, precision="fp64", start=None, device="cpu"):
    """Test a law alone under a constant velocity gradient. Returns the Kirchhoff stress and a dict of the history,
    which can be the `start` of the next call.

    A law takes I + dt L as the deformation of one step. In the solver this is consistent with the local affine velocity
    of MLS-MPM: particles move by dt times the velocity of the grid. Here the flow is continuous, and its deformation in
    dt is exp(dt L). So the law gets (exp(dt L) - I) / dt. With L itself, a rotation would add a volume strain of
    (angle per step)^2 in every step.
    """
    n, law = numbers(precision), material.law(precision)
    dt = time / steps
    L = np.array(L, float).reshape(3, 3)
    halvings = max(0, math.ceil(math.log2(max(dt * np.linalg.norm(L), 1e-300))))    # the series needs a small step
    term = L.copy()
    A = dt / 2**halvings * L
    for i in range(2, 30):                  # exponential series
        term = term @ A / i
        L += term
    for i in range(halvings, 0, -1):        # L is (exp(h L) - I) / h for a step h, and becomes that for 2 h
        L += dt / 2 ** (i + 1) * L @ L
    history, tau = wp.zeros(1, dtype=law.History, device=device), wp.zeros(1, dtype=n.mat33, device=device)
    if start:
        first = history.numpy()
        for name, value in start.items():
            first[name] = value
        history.assign(first)
    wp.launch(point_kernel(precision, law), 1, device=device, outputs=[history, tau],
              inputs=[material.params(precision), n.mat33(*np.ravel(L)), n.real(dt), steps])
    end = history.numpy()[0]
    return tau.numpy()[0].astype(float), {name: end[name].astype(float) for name in end.dtype.names}
