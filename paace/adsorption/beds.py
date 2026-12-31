"""Gas adsorption. Use kg of solute per kg of solid unless marked volumetric."""

from math import sqrt

from ..hydraulics.constants import STANDARD_TEMPERATURE_K as T0


def fixed_bed(mass, capacity, density, depth, speed, concentration):
    """Charge (kg), cross section (m²) and time to uptake (s), inputs in SI."""
    if min(mass, capacity, density, depth, speed, concentration) <= 0:
        raise ValueError("Positive uptake, working capacity and flow required")
    charge = mass / capacity
    area = charge / (density * depth)
    return charge, area, mass / (area * speed * concentration)


def breakthrough(depth, speed, grain, b1, b2):
    """Shilov service and lost time. Match time units of b2 and speed.

    With length in m and time in min, b2 is in sqrt(min/m).
    """
    if min(depth, speed, grain, b1, b2) <= 0:
        raise ValueError("Expected positive layer and kinetic parameters")
    lost = b2 * grain / sqrt(speed)
    service = b1 * depth / speed - lost
    if service < 0:
        raise ValueError("Layer too thin for the Shilov approximation")
    return service, lost


def transfer_point(p, loading, reference, target):
    """Transfer a pore filling. Return pressure and kg/kg.

    Each fluid tuple gives °C, saturation pressure, liquid density and
    molar mass. Use the same units on both sides.
    """
    t1, ps1, rho1, m1 = reference
    t2, ps2, rho2, m2 = target
    if min(ps1, ps2, t1+T0, t2+T0, rho1, rho2, m1, m2) <= 0:
        raise ValueError("Invalid fluid data")
    if loading < 0 or not 0 <= p <= ps1:
        raise ValueError("Invalid reference point")
    affinity = (m2/rho2) / (m1/rho1)
    return ps2 * (p/ps1)**(affinity*(t1+T0)/(t2+T0)), loading*rho2/rho1


def solid_speed(gas_speed, inlet, outlet, capacity):
    """Solid velocity in m/s from capacity change in kg per m³ of bed."""
    if not inlet > outlet >= 0 or min(gas_speed, capacity) <= 0:
        raise ValueError("Need positive uptake and working capacity")
    return gas_speed * (inlet-outlet) / capacity


def heat_of_uptake(solute, solid, molar_mass, factor, exponent):
    """Integral heat (kJ/kg solid, kJ total). Masses in kg, M in kg/kmol.

    The heat estimate uses normal litres per kg of solid and factor in kJ units.
    """
    if min(solid, molar_mass, factor, exponent) <= 0 or solute < 0:
        raise ValueError("Check heat correlation and masses")
    per_kg = factor * (22400*solute/(molar_mass*solid))**exponent
    return per_kg, per_kg*solid


def fluid(name, t):
    """Liquid data for transfer_point. Pressure in mmHg, M in kg/kmol."""
    from CoolProp.CoolProp import PropsSI
    from ..hydraulics.constants import MMHG_TO_PA as mm

    p, rho = PropsSI(["P","D"],"T",T0+t,"Q",0,name)
    return t, p/mm, rho, 1000*PropsSI("M",name)
