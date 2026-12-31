"""Gas properties module for applied hydraulics calculations."""

from .constants import STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_K


def gas_volume(normal_volume, pressure, temperature,
               normal_pressure=STANDARD_PRESSURE_PA, normal_temperature=0):
    """
    Recalculate gas volume from normal conditions to required conditions.

    Args:
        normal_volume: Volume at normal conditions
        pressure: Pressure in Pa
        temperature: Temperature in Celsius
        normal_pressure: Reference pressure in Pa (default 101325)
        normal_temperature: Normal temperature in Celsius (default 0°C)

    Returns:
        Volume at specified conditions
    """
    t = STANDARD_TEMPERATURE_K + temperature
    t0 = STANDARD_TEMPERATURE_K + normal_temperature
    if min(t, t0, pressure, normal_pressure) <= 0:
        raise ValueError("Absolute pressures and temperatures must be positive")
    return normal_volume * (t / t0) * (normal_pressure / pressure)


def gas_mixture_viscosity(viscosities, volumes, masses):
    """
    Calculate viscosity of a gas mixture.

    Args:
        viscosities: List of viscosities of components
        volumes: List of volume fractions
        masses: List of molecular masses

    Returns:
        Viscosity of the mixture
    """
    n = len(viscosities)
    if not n or n != len(volumes) or n != len(masses):
        raise ValueError("Supply the same number of properties for each component")
    if min(viscosities) <= 0 or min(masses) <= 0 or min(volumes) < 0 or sum(volumes) <= 0:
        raise ValueError("Invalid mixture properties")
    mixture_mass = 0
    adjusted_viscs = 0

    for i in range(n):
        partial_mass = volumes[i] * masses[i]
        mixture_mass += partial_mass
        adjusted_viscs += partial_mass / viscosities[i]

    return mixture_mass / adjusted_viscs


def gas_viscosity_temp(mu, temperature, constant=100):
    """
    Calculate gas viscosity at different temperatures.

    Args:
        mu: Reference viscosity
        temperature: Temperature in Kelvin
        constant: Constant (default 100)

    Returns:
        Viscosity at temperature
    """
    ratio = temperature / STANDARD_TEMPERATURE_K
    return mu * (STANDARD_TEMPERATURE_K + constant) / (temperature + constant) * ratio**1.5


def mole_fractions(component_masses, molar_masses):
    """Ideal-gas volume fractions from two mappings keyed by component."""
    if any(mass < 0 for mass in component_masses.values()):
        raise ValueError("Component masses must be nonnegative")
    amounts = {name: mass / molar_masses[name] for name, mass in component_masses.items()}
    total = sum(amounts.values())
    if total <= 0:
        raise ValueError("Empty mixture")
    return {name: amount / total for name, amount in amounts.items()}
