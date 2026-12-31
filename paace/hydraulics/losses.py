"""Flow resistance and shaft/input power. SI throughout. Darcy factors."""

from math import log10, pi, sqrt

from .constants import GRAVITY
from .fluid_mechanics import reynolds
from .geometry import area


def dynamic_pressure(rho, velocity):
    """Velocity pressure in Pa."""
    return rho * velocity**2 / 2


def darcy_factor(re, relative_roughness=0):
    """Circular pipe, e/d dimensionless.

    For 2300 ≤ Re ≤ 10000 this is an estimate on the turbulent branch.
    Use Blasius for smooth pipes below 10⁵, otherwise use the logarithmic roughness correlation.
    """
    if re <= 0 or not 0 <= relative_roughness < 1:
        raise ValueError("Require Re > 0 and 0 ≤ e/d < 1")
    if re < 2300:
        return 64 / re
    if relative_roughness == 0 and re < 1e5:
        return 0.316 / re**0.25
    return (-2 * log10(relative_roughness / 3.7 + (6.81 / re)**0.9))**-2


def friction_loss(rho, velocity, length, diameter, factor):
    """Darcy–Weisbach pressure drop (Pa) for a known Darcy factor."""
    return factor * length / diameter * dynamic_pressure(rho, velocity)


def darcy_factor_from_loss(drop, rho, velocity, length, diameter):
    """Infer a Darcy factor from straight-pipe friction alone (Pa).

    Remove static, local and kinetic pressure changes first. Divide out
    any coil or temperature correction applied to the friction term.
    """
    if drop < 0 or min(rho, velocity, length, diameter) <= 0:
        raise ValueError("Require nonnegative friction loss and positive flow data")
    return drop / friction_loss(rho, velocity, length, diameter, 1)


def pipe_pressure(rho, velocity, length, diameter, factor, *,
                  zeta=0, lift=0, back_pressure=0, outlet=True):
    """Required pressure rise (Pa).

    zeta excludes exit loss. Set outlet=False for equal end velocities.
    lift is z₂ − z₁ in m, back_pressure is p₂ − p₁ in Pa.
    """
    friction = friction_loss(rho, velocity, length, diameter, factor)
    local = (zeta + int(outlet)) * dynamic_pressure(rho, velocity)
    return back_pressure + rho * GRAVITY * lift + friction + local


def input_power(flow, pressure, efficiency):
    """Power in W for Q in m³/s, pressure rise in Pa, efficiency as a fraction."""
    if not 0 < efficiency <= 1:
        raise ValueError("Efficiency must be in (0, 1]")
    return flow * pressure / efficiency


def poiseuille_flow(pressure, length, diameter, mu):
    """Volume flow (m³/s), fully developed laminar flow in a round pipe."""
    return pi * diameter**4 * pressure / (128 * mu * length)


def meter_flow(delta_p, rho, throat, coefficient, *, upstream=None):
    """Incompressible flow (m³/s) through a restriction.

    For a coefficient already including velocity of approach, omit
    upstream. For a Venturi discharge coefficient give the upstream diameter.
    """
    if upstream is not None and upstream <= throat:
        raise ValueError("Upstream diameter must exceed throat diameter")
    correction = 1 if upstream is None else 1 - (throat / upstream)**4
    return coefficient * area(throat) * sqrt(2 * delta_p / (rho * correction))


def dry_ring_loss(height, superficial_velocity, voidage, specific_area, rho, mu):
    """Random dry rings. Return gas Re and pressure drop in Pa."""
    if not 0 < voidage < 1 or specific_area <= 0 or superficial_velocity <= 0:
        raise ValueError("Check bed voidage, area per volume and superficial speed")
    diameter = 4 * voidage / specific_area
    velocity = superficial_velocity / voidage
    re = reynolds(velocity, diameter, rho, mu)
    factor = 140 / re if re < 40 else 16 / re**0.2
    return re, friction_loss(rho, velocity, height, diameter, factor)


def coil_factor(diameter, coil_diameter):
    """Multiplier of straight-pipe friction loss for a coil."""
    return 1 + 3.54 * diameter / coil_diameter


def pipe_diameter(flow, length, head_loss, factor):
    """Bore in m given flow in m³/s and allowable friction head in m."""
    if min(flow, length, head_loss, factor) <= 0:
        raise ValueError("Flow, length, head and factor must be positive")
    return (8 * factor * length * flow**2 / (pi**2 * GRAVITY * head_loss))**0.2


def gravity_velocity(head, length, diameter, zeta, factor):
    """Free discharge speed (m/s) from a large tank, excluding exit from zeta."""
    return sqrt(2 * GRAVITY * head / (1 + zeta + factor * length / diameter))
