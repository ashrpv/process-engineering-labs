"""Concentration bases and vapor equilibrium."""

from math import exp, log

from ..hydraulics.constants import STANDARD_TEMPERATURE_K as T0
from ..hydraulics.correlations import interpolate


def ratio(x):
    """Fraction of mixture → amount per unit of carrier (mass or moles)."""
    if not 0 <= x < 1:
        raise ValueError("A nonzero amount of carrier is required")
    return x/(1-x)


def fraction(loading):
    """Amount per unit of carrier → fraction of mixture."""
    if loading < 0:
        raise ValueError("Negative loading")
    return loading/(1+loading)


def binary_mole_fraction(concentration, density, solute_mass, carrier_mass):
    """Solute kmol/m³ and mixture kg/m³, molar masses in kg/kmol."""
    if min(density, solute_mass, carrier_mass) <= 0 or concentration < 0:
        raise ValueError("Invalid concentration, density or molar mass")
    remaining = density-concentration*solute_mass
    if remaining < 0:
        raise ValueError("Solute mass cannot exceed total mass")
    return concentration/(concentration+remaining/carrier_mass)


def additive_density(components):
    """Density in kg/m³ from (amount in kmol, kg/kmol, kg/m³) triples."""
    mass = volume = 0.
    for amount, molar_mass, density in components:
        if amount < 0 or min(molar_mass, density) <= 0:
            raise ValueError("Invalid component data")
        mass += amount*molar_mass
        volume += amount*molar_mass/density
    if not volume:
        raise ValueError("Empty mixture")
    return mass/volume


def vapor_pressure(fluid, t):
    """Saturation pressure in Pa at t °C, pure fluid."""
    from CoolProp.CoolProp import PropsSI

    return PropsSI("P", "T", t+T0, "Q", 0, fluid)


def log_pressure(t, first, second):
    """Interpolate ln(p) against 1/T between (°C, pressure) points."""
    t1, p1 = first
    t2, p2 = second
    if min(t, t1, t2) <= -T0 or min(p1, p2) <= 0:
        raise ValueError("Invalid state")
    points = sorted([(1/(t1+T0), log(p1)), (1/(t2+T0), log(p2))])
    return exp(interpolate(1/(t+T0), points))


def condensation(y_in, p_sat, total):
    """Recovered fraction, fixed inert flow. Pressures must use the same units."""
    if not 0 < y_in < 1 or total <= 0 or p_sat < 0:
        raise ValueError("Invalid inlet or pressure")
    if p_sat >= y_in*total:
        return 0.
    return 1-ratio(p_sat/total)/ratio(y_in)


def raoult(x_ratio, volatility):
    """Equilibrium mole ratio Y* at X, volatility = p_sat / total pressure."""
    if x_ratio < 0 or volatility <= 0:
        raise ValueError("Invalid loading or saturation pressure")
    return ratio(volatility*fraction(x_ratio))
