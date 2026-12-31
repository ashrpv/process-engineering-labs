"""Gravity separation and measured settling curves."""

from dataclasses import dataclass
from math import pi, sqrt

from ..hydraulics.constants import GRAVITY, STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_K
from ..hydraulics.gas_properties import gas_viscosity_temp, gas_volume
from .charts import log_read


def air_properties(t):
    """Dry air at 1 atm and t °C. Return kg/m³ and Pa s, using the ideal gas law and Sutherland viscosity."""
    return (1.293 / gas_volume(1, STANDARD_PRESSURE_PA, t),
            gas_viscosity_temp(17.3e-6, STANDARD_TEMPERATURE_K + t, 124))


@dataclass(frozen=True)
class Settling:
    """Heavier particles in a fluid. Densities in kg/m³, viscosity in Pa s."""

    solid: float
    fluid: float
    mu: float

    def __post_init__(self):
        if not self.solid > self.fluid > 0 or self.mu <= 0:
            raise ValueError("Require solid > fluid > 0 and positive viscosity")

    def stokes(self, d, acceleration=GRAVITY):
        """Free speed in m/s under constant acceleration. Check Re < 0.2 separately."""
        if d <= 0 or acceleration <= 0:
            raise ValueError("Diameter and acceleration must be positive")
        return d**2 * (self.solid - self.fluid) * acceleration / (18 * self.mu)

    def stokes_diameter(self, speed, acceleration=GRAVITY):
        """Inverse Stokes relation, in m."""
        if speed <= 0:
            raise ValueError("Speed must be positive")
        return sqrt(speed / self.stokes(1, acceleration))

    def archimedes(self, d):
        """Ar."""
        if d <= 0:
            raise ValueError("Diameter must be positive")
        return d**3 * GRAVITY * (self.solid - self.fluid) * self.fluid / self.mu**2

    def ly(self, speed):
        """Lyashchenko number."""
        if speed <= 0:
            raise ValueError("Speed must be positive")
        return speed**3 * self.fluid**2 / (self.mu * (self.solid - self.fluid) * GRAVITY)

    def terminal(self, d, *, ar_ly=None):
        """Terminal speed in m/s. Default to the isolated sphere correlation.

        Supply increasing (Ar, Ly) pairs for another particle geometry.
        """
        if ar_ly is None:
            return self.suspension_speed(d)
        ar = self.archimedes(d)
        re = (ar * log_read(ar, ar_ly))**(1/3)
        return re * self.mu / (self.fluid * d)


    def suspension_speed(self, d):
        """Isolated sphere at the upper limit of fluidization, m/s."""
        ar = self.archimedes(d)
        re = ar / (18 + 0.61 * sqrt(ar))
        return re * self.mu / (self.fluid * d)

    def equivalent_diameter(self, speed, *, ar_ly):
        """Inverse of terminal() for the same increasing (Ar, Ly) data."""
        if any(a >= b for (a, _), (b, _) in zip(ar_ly, ar_ly[1:])):
            raise ValueError("Archimedes numbers must increase")
        ar = log_read(self.ly(speed), [(ly, a) for a, ly in ar_ly])
        return (ar / self.archimedes(1))**(1/3)


def thickener_area(feed, inlet, sludge, liquid_density, speed):
    """Area in m² from feed in kg/s, solids mass fractions and actual speed."""
    if not 0 < inlet < sludge <= 1 or min(feed, speed, liquid_density) <= 0:
        raise ValueError("Invalid thickener duty")
    return feed * (1 - inlet / sludge) / (liquid_density * speed)


def cyclone_size(flow, rho, zeta, specific_loss):
    """Return velocity (m/s), diameter (m) and pressure drop (Pa)."""
    if min(flow, rho, zeta, specific_loss) <= 0:
        raise ValueError("Positive flow, density and loss parameters required")
    speed = sqrt(2 * specific_loss / zeta)
    return speed, sqrt(4 * flow / (pi * speed)), rho * specific_loss
