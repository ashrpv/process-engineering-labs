"""Fluid mechanics module for applied hydraulics calculations."""

import math

from .geometry import area


def reynolds(velocity, diameter, rho, mu):
    """Re based on mean speed, hydraulic diameter, density and dynamic viscosity (SI)."""
    if min(diameter, rho, mu) <= 0:
        raise ValueError("Diameter, density and viscosity must be positive")
    return abs(velocity) * diameter * rho / mu


def flow_regime(re):
    """Conventional flow bands for a straight pipe."""
    if re < 2300:
        return "Ламинарное течение"
    if re <= 10000:
        return "Переходное течение"
    return "Турбулентное течение"


def shell_area(n_tubes, tube_outer_d, hull_inner_d):
    """Free cross section (m²) of a shell without baffles. Diameters in m."""
    free_area = area(hull_inner_d) - n_tubes * area(tube_outer_d)
    if free_area <= 0 or n_tubes < 1:
        raise ValueError("Check number of tubes and shell dimensions")
    return free_area


def reynolds_tube_tube(flow_rate, tube_inner, tube_outer, mu, rho):
    """
    Calculate Reynolds number for flow in tube-in-tube heat exchanger.

    Args:
        flow_rate: Flow rate in m^3/h
        tube_inner: Inner tube diameter in m
        tube_outer: Outer tube diameter in m
        mu: Dynamic viscosity in Pa*s
        rho: Density in kg/m3

    Returns:
        Reynolds number
    """
    velocity = velocity_tube_tube(flow_rate, tube_inner, tube_outer)
    equi_dia = equi_diameter_tube_tube(tube_inner, tube_outer)
    return reynolds(velocity, equi_dia, rho, mu)


def regime_tube_tube(flow_rate, tube_inner, tube_outer, mu, rho):
    """
    Determine flow regime for tube-in-tube heat exchanger.

    Args:
        flow_rate: Flow rate in m^3/h
        tube_inner: Inner tube diameter in m
        tube_outer: Outer tube diameter in m
        mu: Dynamic viscosity in Pa*s
        rho: Density in kg/m3

    Returns:
        Flow regime as string
    """
    re = reynolds_tube_tube(flow_rate, tube_inner, tube_outer, mu, rho)

    return flow_regime(re)


def velocity_tube_tube(flow_rate, tube_inner, tube_outer):
    """
    Calculate velocity in tube-in-tube heat exchanger.

    Args:
        flow_rate: Flow rate in m^3/h
        tube_inner: Inner tube diameter in m
        tube_outer: Outer tube diameter in m

    Returns:
        Velocity in m/s
    """
    return velocity_hull_tube(flow_rate, 1, tube_inner, tube_outer)


def velocity_hull_tube(flow_rate, n_tubes, tube_outer_d, hull_inner_d):
    """
    Calculate velocity in shell-and-tube heat exchanger.

    Args:
        flow_rate: Flow rate in m^3/h
        n_tubes: Number of tubes
        tube_outer_d: Outer tube diameter in m
        hull_inner_d: Inner shell diameter in m

    Returns:
        Velocity in m/s
    """
    # Flow in m^3/h, velocity in m/s
    free_area = shell_area(n_tubes, tube_outer_d, hull_inner_d)
    return flow_rate / (3600 * free_area)


def equi_diameter_tube_tube(tube_inner_d, tube_outer_d):
    """
    Calculate equivalent diameter for tube-in-tube heat exchanger.

    Args:
        tube_inner_d: Inner tube diameter in m
        tube_outer_d: Outer tube diameter in m

    Returns:
        Equivalent diameter in m
    """
    return equi_diameter_hull_tube(1, tube_inner_d, tube_outer_d)


def equi_diameter_hull_tube(n_tubes, tube_outer_d, hull_inner_d):
    """
    Calculate equivalent diameter for shell-and-tube heat exchanger.

    Args:
        n_tubes: Number of tubes
        tube_outer_d: Outer tube diameter in m
        hull_inner_d: Inner shell diameter in m

    Returns:
        Equivalent diameter in m
    """
    free_area = shell_area(n_tubes, tube_outer_d, hull_inner_d)
    perimeter = math.pi * (hull_inner_d + n_tubes * tube_outer_d)
    return 4 * free_area / perimeter
