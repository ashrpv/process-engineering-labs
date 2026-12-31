"""Monodisperse gas-fluidized beds. Velocities refer to the full vessel area."""

from math import isclose, log, sqrt

from ..hydraulics.constants import GRAVITY
from ..hydraulics.fluid_mechanics import reynolds
from .charts import log_read
from .settling import Settling


def minimum_speed(system: Settling, diameter):
    """Minimum fluidization velocity in m/s for initial voidage 0.40."""
    ar = system.archimedes(diameter)
    return ar / (1400 + 5.22 * sqrt(ar)) * system.mu / (system.fluid * diameter)


def critical_diameter(system, speed, lower, upper):
    """Invert the minimum fluidization velocity within supplied diameter bounds in m."""
    if not minimum_speed(system, lower) <= speed <= minimum_speed(system, upper):
        raise ValueError("Bounds must bracket the critical speed")
    for _ in range(60):
        mid = (lower + upper) / 2
        if minimum_speed(system, mid) < speed:
            lower = mid
        else:
            upper = mid
    return (lower + upper) / 2


def voidage(system, diameter, speed):
    """Expanded bed void fraction. Check onset and entrainment separately."""
    if speed <= 0:
        raise ValueError("Use positive superficial speed")
    re = reynolds(speed, diameter, system.fluid, system.mu)
    return ((18 * re + 0.36 * re**2) / system.archimedes(diameter))**0.21


def chart_voidage(ar, ly, *, curves):
    """Interpolate log Ly between user-provided voidage: (Ar, Ly) curves."""
    from ..hydraulics.correlations import interpolate

    if ly <= 0 or len(curves) < 2 or not all(0 < e < 1 for e in curves):
        raise ValueError("Provide positive Ly and at least two valid void fractions")
    levels = [(log_read(ar, points), e) for e, points in sorted(curves.items())]
    if any(a >= b for (a, _), (b, _) in zip(levels, levels[1:])):
        raise ValueError("Ly must increase with voidage")
    for value, eps in levels:
        if isclose(value, ly, rel_tol=1e-13):
            return eps
    return interpolate(log(ly), [(log(value), eps) for value, eps in levels])


def bed_height(initial, eps, packed=0.4):
    """Expansion at constant solids volume per unit area."""
    if not 0 < packed <= eps < 1 or initial <= 0:
        raise ValueError("Require positive height and packed ≤ voidage < 1")
    return initial * (1 - packed) / (1 - eps)


def bed_loss(system, height, eps):
    """Fluidized layer pressure drop in Pa, excluding the distributor."""
    if not 0 < eps < 1 or height <= 0:
        raise ValueError("Invalid bed height or void fraction")
    return (system.solid - system.fluid) * GRAVITY * height * (1 - eps)
