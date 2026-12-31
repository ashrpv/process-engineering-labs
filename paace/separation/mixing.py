"""Impellers. Supply shaft speed in revolutions per second."""

from dataclasses import dataclass

from .charts import log_read


def mixing_re(rho, mu, speed, diameter):
    """Impeller Reynolds number, SI."""
    if min(rho, mu, speed, diameter) <= 0:
        raise ValueError("Positive density, viscosity, speed and diameter required")
    return rho * speed * diameter**2 / mu


def shaft_power(rho, speed, diameter, number):
    """Steady shaft power in W from a dimensionless power number."""
    if min(rho, speed, diameter, number) <= 0:
        raise ValueError("Positive density, speed, diameter and power number required")
    return number * rho * speed**3 * diameter**5


@dataclass(frozen=True)
class PowerLaw:
    """K = c / Re**m for one geometry and regime. Check Re after inversion."""

    c: float
    m: float

    def __post_init__(self):
        if self.c <= 0 or not 0 <= self.m < 2.5:
            raise ValueError("Require positive c and 0 ≤ m < 2.5")

    def power(self, rho, mu, speed, diameter):
        re = mixing_re(rho, mu, speed, diameter)
        return shaft_power(rho, speed, diameter, self.c / re**self.m)

    def speed_for(self, rho, mu, power, diameter):
        """Shaft revolutions per second for a given power in W."""
        if power <= 0:
            raise ValueError("Power must be positive")
        return (power / self.power(rho, mu, 1, diameter))**(1 / (3 - self.m))

    def diameter_for(self, rho, mu, speed, power):
        """Impeller diameter in m for a given power in W."""
        if power <= 0:
            raise ValueError("Power must be positive")
        return (power / self.power(rho, mu, speed, 1))**(1 / (5 - 2*self.m))


def chart_diameter(rho, mu, speed, power, points):
    """Invert log-log K(Re) readings exactly along each segment at fixed speed.

    At fixed n, d ∝ Re**0.5, so log(power) is linear in log(d) on each
    segment. log_read rejects nonmonotone power and extrapolation.
    """
    if min(rho, mu, speed, power) <= 0:
        raise ValueError("Positive operating parameters required")
    curve = []
    for re, number in points:
        diameter = (re * mu / (rho * speed))**0.5
        curve.append((shaft_power(rho, speed, diameter, number), diameter))
    return log_read(power, curve)
