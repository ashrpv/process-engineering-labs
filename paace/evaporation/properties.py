"""Steam, solution and reference-fluid estimates. Pa absolute, °C, SI units."""

from dataclasses import dataclass
from math import log10

from ..heat_transfer.phases import saturation
from ..hydraulics.constants import STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_K as T0


def compound_cp(molar_mass, atoms, *, contributions):
    """Estimate J/(kg K) using caller-supplied atomic terms in kJ/(kmol K).

    Use one consistent phase and temperature for all terms. No fallback for
    missing species. The molar mass must refer to the same formula in kg/kmol.
    """
    if molar_mass <= 0 or not atoms or min(atoms.values()) <= 0:
        raise ValueError("Check molar mass and stoichiometry")
    if any(atom not in contributions or contributions[atom] <= 0 for atom in atoms):
        raise ValueError("Missing or nonpositive atomic contribution")
    return 1000 * sum(n * contributions[a] for a, n in atoms.items()) / molar_mass


def water_pressure(t):
    """Saturation pressure of water in Pa."""
    from CoolProp.CoolProp import PropsSI

    return PropsSI("P", "T", T0+t, "Q", 0, "Water")


def vapor_enthalpy(pressure):
    """Saturated water vapor enthalpy in J/kg on the CoolProp water reference."""
    from CoolProp.CoolProp import PropsSI

    return PropsSI("H", "P", pressure, "Q", 1, "Water")


def compress_steam(inlet, outlet):
    """Isentropic compression of saturated steam. Return specific work in J/kg."""
    from CoolProp.CoolProp import PropsSI

    if not 0 < inlet <= outlet:
        raise ValueError("Check absolute pressures")
    if inlet == outlet:
        return 0.
    entropy = saturation(inlet).vapor_entropy
    return PropsSI("H", "P", outlet, "S", entropy, "Water") - vapor_enthalpy(inlet)


def babo(boiling_at_normal, pressure, correction=0):
    """Boiling °C by constant pressure ratio, optional signed correction K."""
    if pressure <= 0:
        raise ValueError("Absolute pressure must be positive")
    ratio = STANDARD_PRESSURE_PA / water_pressure(boiling_at_normal)
    return saturation(pressure/ratio).temperature + correction


def kistyakovsky(temperature, molar_mass):
    """Latent heat (J/kg) of a nonpolar liquid at 1 atm, kg/kmol."""
    t = temperature + T0
    if min(t, molar_mass) <= 0:
        raise ValueError("Check temperature and molar mass")
    return 19.2e3 * t / molar_mass * (1.91+log10(t))


@dataclass(frozen=True)
class Duhring:
    """Linear relation between boiling temperatures at equal pressures.

    The slope is d(reference temperature)/d(solution temperature).
    Supply two points (substance °C, reference °C).
    """

    first: tuple[float, float]
    second: tuple[float, float]

    def __post_init__(self):
        if (self.second[0]-self.first[0])*(self.second[1]-self.first[1]) <= 0:
            raise ValueError("Expected two distinct points with a positive slope")

    @property
    def slope(self):
        return (self.second[1]-self.first[1])/(self.second[0]-self.first[0])

    def reference(self, t):
        return self.first[1] + self.slope*(t-self.first[0])

    def boiling(self, reference_t):
        return self.first[0] + (reference_t-self.first[1])/self.slope

    def latent(self, reference_t, reference_heat, molar_mass, reference_mass=18):
        """Estimate latent heat from the reference liquid, J/kg.

        Use molar masses of the vaporizing substances (solvent for a solution).
        """
        t, theta = self.boiling(reference_t)+T0, reference_t+T0
        if min(t, theta, reference_heat, molar_mass, reference_mass) <= 0:
            raise ValueError("Check temperatures, heat and molar masses")
        return reference_heat*(reference_mass/molar_mass)*(t/theta)**2*self.slope


def separator_temperature(mean_pressure, hydrostatic_drop):
    """Saturation °C in the vapor space from mean liquid pressure."""
    if hydrostatic_drop < 0:
        raise ValueError("Negative hydrostatic boiling point rise")
    return saturation(mean_pressure).temperature - hydrostatic_drop
