"""Centrifuge models.

Length in m, density in kg/m³, speed in rpm, pressure in Pa. Both capacity
correlations return m³/h, not m³/s.
"""

from math import pi, sqrt

from ..hydraulics.constants import GRAVITY


def omega(rpm):
    """Angular speed in rad/s."""
    if rpm < 0:
        raise ValueError("Use the magnitude of the speed")
    return pi * rpm / 30


def factor(radius, rpm):
    """Local radial acceleration divided by gravity."""
    if radius < 0:
        raise ValueError("Radius cannot be negative")
    return omega(rpm)**2 * radius / GRAVITY


def wall_pressure(rho, inner, outer, rpm):
    """Gauge pressure across an annulus in rigid rotation."""
    if rho <= 0 or not 0 <= inner < outer:
        raise ValueError("Invalid density or liquid radii")
    return rho * omega(rpm)**2 * (outer**2 - inner**2) / 2


def ring_speed_limit(stress, steel, radius, thickness, fluid=0, free_radius=0):
    """Illustrative thin-ring stress balance, without perforations or end effects.

    Hoop stress = steel * v² + pressure * radius / thickness. Not a design rating.
    """
    if min(stress, steel, radius, thickness) <= 0 or fluid < 0 or not 0 <= free_radius < radius:
        raise ValueError("Invalid ring or load")
    load = fluid * (1 - (free_radius / radius)**2) * radius / (2 * thickness)
    return sqrt(stress / (steel + load))


def spin_energy(drum_mass, load, radius, rpm, fill, wall=0):
    """Drum and charge energies (J), including a uniform annular load."""
    if min(drum_mass, radius) <= 0 or min(load, wall) < 0 or not 0 < fill <= 1:
        raise ValueError("Invalid drum or charge")
    w = omega(rpm)
    drum = drum_mass * (w * (radius + wall))**2 / 2
    charge = load * (w * radius)**2 * (1 - fill / 2) / 2
    return drum, charge


def friction_power(mass, shaft_diameter, outer_radius, rpm, air_density, friction, beta=2.3):
    """Bearing and aerodynamic losses in W at the specified speed."""
    if min(mass, shaft_diameter, outer_radius, air_density) <= 0 or min(friction, beta) < 0:
        raise ValueError("Invalid friction parameters")
    w = omega(rpm)
    bearings = friction * mass * GRAVITY * w * shaft_diameter / 2
    drag = 2.94e-3 * beta * outer_radius**2 * (w * outer_radius)**3 * air_density
    return bearings, drag


def clarifier_capacity(radius, length, rpm, speed, efficiency, duty=1):
    """AOG feed with duty fraction. Use free surface radius and Stokes m/s."""
    if min(radius, length, speed) <= 0 or not (0 < efficiency <= 1 and 0 < duty <= 1):
        raise ValueError("Invalid settling duty")
    return 3600 * 2 * pi * radius * length * factor(radius, rpm) * speed * efficiency * duty


def decanter_capacity(diameter, length, rpm, delta_rho, mu, particle):
    """NOGSh feed. Use overflow cylinder dimensions, Pa s and particle m."""
    if min(diameter, length, rpm, delta_rho, mu, particle) <= 0:
        raise ValueError("Positive geometry, speed and material parameters required")
    return 3.5 * diameter**2 * length * delta_rho * (particle * rpm)**2 / mu


def decanter_cut(diameter, length, rpm, delta_rho, mu, feed):
    """NOGSh limiting particle diameter in m, feed in m³/h."""
    if feed <= 0:
        raise ValueError("Feed must be positive")
    return sqrt(feed / decanter_capacity(diameter, length, rpm, delta_rho, mu, 1))
