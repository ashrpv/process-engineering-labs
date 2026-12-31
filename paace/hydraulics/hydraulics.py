"""Hydraulics module for applied hydraulics calculations."""

from .constants import (
    GAS_CONSTANT, GRAVITY, KGF_CM2_TO_PA, STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_K,
)


def gas_density_pa(molecular_mass, t, pressure):
    """Ideal gas density (kg/m³) for M in kg/kmol, t in °C, absolute p in Pa."""
    temperature = STANDARD_TEMPERATURE_K + t
    if min(pressure, temperature, molecular_mass) <= 0:
        raise ValueError("Molar mass, absolute pressure and temperature must be positive")
    return pressure * molecular_mass / (GAS_CONSTANT * temperature)


def gas_density(molecular_mass, t, p):
    """
    Calculate gas density at given temperature and pressure.
    
    Args:
        molecular_mass: Molecular mass
        t: Temperature in Celsius
        p: Pressure in atm
        
    Returns:
        Gas density in kg/m3
    """
    # Temperature should be entered in degrees Celsius, pressure - in atm
    # Result in kg/m3
    return gas_density_pa(molecular_mass, t, p * STANDARD_PRESSURE_PA)


def pressure_static(rho, h):
    """
    Calculate static pressure using the basic hydrostatic equation.
    
    Args:
        rho: Density in kg/m3
        h: Height in meters
        
    Returns:
        Pressure in Pa
    """
    # Density and height should be provided in SI units
    return rho * h * GRAVITY


def hydrostatic_pressure_kgs(rho, h):
    """
    Calculate hydrostatic pressure in kgf/cm2.
    
    Args:
        rho: Density in kg/m3
        h: Height in meters
        
    Returns:
        Pressure in kgf/cm2
    """
    return pressure_static(rho, h) / KGF_CM2_TO_PA


def hydraulic_press(d_small, d_large, force):
    """
    Calculate force multiplication in a hydraulic press.
    
    Args:
        d_small: Diameter of small piston in mm
        d_large: Diameter of large piston in mm
        force: Input force
        
    Returns:
        Output force
    """
    ratio = (d_large / d_small) ** 2
    return force * ratio
