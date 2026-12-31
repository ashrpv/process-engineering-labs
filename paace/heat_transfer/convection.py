"""Single-phase heat transfer in SI units."""

from math import pi

from ..hydraulics.constants import GRAVITY
from ..hydraulics.fluid_mechanics import reynolds


def tube_flow(volume, count, diameter):
    """Mean velocity (m/s) for volume in m³/s and parallel tubes of given ID."""
    if min(volume, count, diameter) <= 0:
        raise ValueError("Positive flow, number of tubes and diameter required")
    return 4 * volume / (count * pi * diameter**2)


def flow_re(fluid, speed, diameter):
    """Re at the specified fluid state."""
    return reynolds(speed, diameter, fluid.rho, fluid.mu)


def turbulent(re, pr, pr_ratio=1, entrance=1):
    """Turbulent tube Nu with a user-supplied entrance factor."""
    if re < 10000 or min(pr, pr_ratio) <= 0 or entrance < 1:
        raise ValueError("Check turbulent regime, Pr and entrance factor")
    return .021 * entrance * re**.8 * pr**.43 * pr_ratio**.25


def air_coefficient(fluid, speed, diameter, *, baffled=False):
    """Long air tubes (ID) or staggered baffled bundle (OD)."""
    re = flow_re(fluid, speed, diameter)
    if baffled and re > 1000:
        nu = .356 * .6 * re**.6
    elif not baffled and re >= 10000:
        nu = .018 * re**.8
    else:
        raise ValueError("Air flow outside correlation range")
    return nu * fluid.k / diameter


def rayleigh(fluid, size, delta):
    """Gr·Pr using the absolute temperature difference."""
    if fluid.beta is None or fluid.beta <= 0 or size <= 0:
        raise ValueError("Positive expansion coefficient and size required")
    return GRAVITY * size**3 * fluid.beta * abs(delta) * fluid.pr / fluid.nu**2


def mixed_tube(fluid, speed, diameter, delta, wall_mu, *, length=None, opposed=False):
    """Return the regime name, Re, Gr·Pr and Nu for internal flow.

    Properties at mean of wall and bulk. delta = wall minus bulk (K).
    Horizontal by default. Set opposed for vertical flow opposing buoyancy.
    No interpolation across transition or the mixed regime gap 10 < Pe d/L < 20.
    Check applicability for the selected geometry and orientation.
    """
    re = flow_re(fluid, speed, diameter)
    ra = rayleigh(fluid, diameter, delta)
    if not 0 < re < 10000 or wall_mu <= 0:
        raise ValueError("Expected 0 < Re < 10000 and positive wall viscosity")
    ratio = fluid.mu / wall_mu
    pr = fluid.pr
    n = .14 if delta > 0 else .25
    if ra < 8e5 and re >= 2300:
        raise ValueError("No correlation for the transition region")
    if ra >= 8e5 and opposed:
        if re <= 250:
            raise ValueError("Opposing flow requires Re > 250")
        eq, nu = "opposing", .037 * re**.75 * pr**.4 * ratio**n
    elif ra >= 8e5 and re >= 3500:
        eq, nu = "high_re", .022 * re**.8 * pr**.4 * ratio**n
    else:
        if length is None or length <= 0:
            raise ValueError("A positive tube length is required")
        gz = re * pr * diameter / length
        if ra < 8e5:
            if gz < 20:
                eq, nu = "fully_developed", 3.66
            else:
                eq, nu = "developing", 1.55 * gz**(1/3) * ratio**.14
        elif gz <= 10:
            eq, nu = "low_graetz", .5 * gz
        elif gz >= 20:
            eq, nu = "mixed", .8 * gz**.4 * ra**.1 * ratio**.14
        else:
            raise ValueError("No mixed-flow fit for 10 < Graetz < 20")
    return eq, re, ra, nu


def free_horizontal(fluid, wall, diameter, delta):
    """External natural convection, horizontal tube, bulk properties."""
    ra = rayleigh(fluid, diameter, delta)
    if not 1e3 < ra < 1e9:
        raise ValueError("Require 1e3 < Gr Pr < 1e9")
    return .5 * (ra * fluid.pr / wall.pr)**.25 * fluid.k / diameter


def falling_film(height, mass_per_width, rho, mu, k, pr):
    """Film Re, Ga and coefficient. Supply kg/(m s) and film properties."""
    if min(height, mass_per_width, rho, mu, k, pr) <= 0:
        raise ValueError("Positive height, mass flux and film properties required")
    re = 4 * mass_per_width / mu
    ga = GRAVITY * height**3 * (rho/mu)**2
    if re >= 2000:
        nu = .01 * (ga*pr*re)**(1/3)
    else:
        nu = .67 * (ga**2 * pr**3 * re)**(1/9)
    return re, ga, nu*k/height


def coil_factor(diameter, turn_diameter):
    """Correction for turbulent flow inside a coil."""
    if not 0 < diameter < turn_diameter:
        raise ValueError("Turn diameter should exceed tube ID")
    return 1 + 3.54 * diameter / turn_diameter


def air_plate(fluid, speed, length):
    """Heat transfer to a long flat plate in turbulent air."""
    re = flow_re(fluid, speed, length)
    if re <= 5e5:
        raise ValueError("Expected turbulent plate flow")
    return .032 * re**.8 * fluid.k / length


def heated_air(normal_rate, pressure, count, diameter, inlet, outlet, hot):
    """Air heated in parallel tubes by isothermal steam.

    Input normal m³/s, Pa, tube count, ID in m and temperatures in °C.
    Return log mean ΔT, velocity at mean conditions (m/s) and air coefficient.
    Verify L/d >= 50 after sizing.
    """
    from ..hydraulics.gas_properties import gas_volume
    from .exchange import lmtd
    from .properties import air

    if not inlet < outlet < hot:
        raise ValueError("Air must warm up and stay below steam temperature")
    delta = lmtd(hot-inlet, hot-outlet)
    mean = hot - delta
    speed = tube_flow(gas_volume(normal_rate, pressure, mean), count, diameter)
    h = air_coefficient(air(mean, pressure), speed, diameter)
    return delta, speed, h
