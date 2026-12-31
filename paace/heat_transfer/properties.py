"""Thermal properties. SI units with temperatures in °C, molecular mass kg/kmol."""

from dataclasses import dataclass


def liquid_conductivity(cp, density, molar_mass, associated=False):
    """Approximation near 30 °C."""
    if min(cp, density, molar_mass) <= 0:
        raise ValueError("Positive liquid properties required")
    a = 3.58e-8 if associated else 4.22e-8
    return a * cp * density * (density/molar_mass)**(1/3)


@dataclass(frozen=True)
class Fluid:
    """Single-phase properties at one temperature. beta in K⁻¹ if available."""

    rho: float
    cp: float
    mu: float
    k: float
    beta: float | None = None

    def __post_init__(self):
        if min(self.rho, self.cp, self.mu, self.k) <= 0:
            raise ValueError("Positive properties required")

    @property
    def pr(self):
        return self.cp * self.mu / self.k

    @property
    def nu(self):
        return self.mu / self.rho


def water(t, pressure=101325):
    """Liquid water at temperature in °C and absolute pressure in Pa."""
    if t < 0:
        raise ValueError("Freezing and supercooling are outside this model")
    return liquid_state("Water", t, pressure)


def air(t, pressure=101325):
    """Dry air using CoolProp for transport and ideal-gas density at low pressure."""
    from CoolProp.CoolProp import PropsSI
    from ..hydraulics.constants import STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_K
    from ..separation.settling import air_properties

    if pressure <= 0 or not 0 <= t <= 100:
        raise ValueError("Require positive pressure and 0 to 100 °C")
    rho, _ = air_properties(t)
    cp, mu, k = PropsSI(["C", "V", "L"], "T", t + STANDARD_TEMPERATURE_K,
                        "P", pressure, "Air")
    return Fluid(rho * pressure / STANDARD_PRESSURE_PA, float(cp), float(mu),
                 float(k), 1 / (t + STANDARD_TEMPERATURE_K))


def methanol(t, pressure=101325):
    """Methanol, liquid phase only."""
    return liquid_state("Methanol", t, pressure)


def toluene(t, pressure=101325):
    """Toluene, liquid phase only."""
    return liquid_state("Toluene", t, pressure)


def liquid_state(name, t, pressure=101325):
    """Thermophysical properties for a single-phase liquid using CoolProp."""
    from CoolProp.CoolProp import PropsSI, PhaseSI
    from ..hydraulics.constants import STANDARD_TEMPERATURE_K

    state = ("T", t + STANDARD_TEMPERATURE_K, "P", pressure, name)
    if PhaseSI(*state) != "liquid":
        raise ValueError("Expected liquid state")
    return Fluid(*map(float, PropsSI(["D", "C", "V", "L", "ISOBARIC_EXPANSION_COEFFICIENT"],
                                    *state)))
