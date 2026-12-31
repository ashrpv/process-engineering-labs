"""Numerical T–s diagrams for single-phase gas isobars, SI units."""

from dataclasses import dataclass

from ..hydraulics.correlations import interpolate


@dataclass(frozen=True)
class State:
    temperature: float  # K
    entropy: float      # J/(kg K)
    enthalpy: float     # J/kg
    density: float      # kg/m³


def gas_isobar(fluid, pressure, t_min, t_max, intervals=300):
    """Sample a CoolProp gas isobar between temperatures in K, pressure in Pa.

    The range must stay above the saturation line at subcritical pressure.
    """
    from CoolProp.CoolProp import PropsSI

    if not 0 < t_min < t_max or pressure <= 0 or intervals < 1:
        raise ValueError("Invalid temperature range, pressure or sample count")
    if PropsSI("ptriple", fluid) < pressure < PropsSI("pcrit", fluid):
        if t_min <= PropsSI("T", "P", pressure, "Q", 1, fluid):
            raise ValueError("Isobar must stay in the gas phase")
    temperatures = [t_min + (t_max-t_min)*i/intervals for i in range(intervals+1)]
    values = PropsSI(["S", "H", "D"], "T", temperatures, "P", pressure, fluid)
    return [State(t, *map(float, row)) for t, row in zip(temperatures, values)]


def at_entropy(isobar, entropy):
    """Read T, h and density at a vertical intersection on a T–s diagram."""
    def value(name):
        return interpolate(entropy, [(p.entropy, getattr(p, name)) for p in isobar])

    return State(value("temperature"), entropy, value("enthalpy"), value("density"))
