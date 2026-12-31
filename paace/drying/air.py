"""Ideal moist air on a dry basis. °C, Pa, kJ/kg dry air."""

from dataclasses import dataclass
from functools import lru_cache
from math import isclose, isfinite

from scipy.optimize import brentq

from ..hydraulics.constants import STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_K
from ..mass_transfer.composition import vapor_pressure

EPS = .622


@lru_cache(maxsize=512)
def ps(t):
    """Pure water saturation pressure. Liquid reference even below 0 °C."""
    return vapor_pressure("Water", t)


def loading(partial, pressure=STANDARD_PRESSURE_PA, mass_ratio=EPS):
    """kg of water per kg of dry carrier gas."""
    if not 0 <= partial < pressure or mass_ratio <= 0:
        raise ValueError("Check partial pressure and molecular masses")
    return mass_ratio * partial / (pressure-partial)


def enthalpy(t, x):
    return 1.01*t + (2493+1.97*t)*x


@dataclass(frozen=True)
class Air:
    """Single gas phase (−25 to 200 °C). Relative humidity in the conventional p/ps sense."""

    t: float
    x: float
    p: float = STANDARD_PRESSURE_PA

    def __post_init__(self):
        if not (-25 <= self.t <= 200 and isfinite(self.x) and isfinite(self.p)):
            raise ValueError("Air model range is −25 to 200 °C with finite inputs")
        if self.x < 0 or self.p <= 0 or self.pv > ps(self.t)*(1+1e-8):
            raise ValueError("Invalid or supersaturated state")

    @property
    def pv(self):
        return self.p * self.x/(EPS+self.x)

    @property
    def rh(self):
        return self.pv/ps(self.t)

    @property
    def h(self):
        return enthalpy(self.t, self.x)

    @property
    def v(self):
        """m³ per kg of dry air."""
        return 287.05*(self.t+STANDARD_TEMPERATURE_K)/(self.p-self.pv)

    @property
    def density(self):
        return (1+self.x)/self.v

    @property
    def dew(self):
        if not self.pv:
            raise ValueError("No dew point for dry air")
        if isclose(self.rh, 1, abs_tol=1e-8):
            return self.t
        if self.pv < ps(-25):
            raise ValueError("Dew point below the chart range")
        return brentq(lambda t: ps(t)-self.pv, -25, self.t)

    @property
    def wet(self):
        """Saturation on the same isenthalp, as on the Ramzin chart."""
        if isclose(self.rh, 1, abs_tol=1e-8):
            return self.t
        return Air.from_h_rh(self.h, 1, self.p).t

    @classmethod
    def from_rh(cls, t, rh, p=STANDARD_PRESSURE_PA):
        if not 0 <= rh <= 1:
            raise ValueError("Relative humidity must be a fraction")
        return cls(t, loading(rh*ps(t), p), p)

    @classmethod
    def from_h_x(cls, h, x, p=STANDARD_PRESSURE_PA):
        if x < 0:
            raise ValueError("Negative humidity ratio")
        return cls((h-2493*x)/(1.01+1.97*x), x, p)

    @classmethod
    def from_h_t(cls, h, t, p=STANDARD_PRESSURE_PA):
        return cls(t, (h-1.01*t)/(2493+1.97*t), p)

    @classmethod
    def from_h_rh(cls, h, rh, p=STANDARD_PRESSURE_PA):
        """Invert the enthalpy on a constant-RH curve between −25 and 200 °C."""
        if not 0 <= rh <= 1 or p <= 0:
            raise ValueError("Check pressure and relative humidity")

        def residual(t):
            partial = rh*ps(t)
            # Multiply by p-pv to avoid a pole near the boiling point.
            return (1.01*t-h)*(p-partial) + EPS*partial*(2493+1.97*t)

        t = brentq(residual, -25, min(200, h/1.01+1e-7))
        return cls.from_rh(t, rh, p)

    @classmethod
    def psychrometer(cls, t, wet, p=STANDARD_PRESSURE_PA, *, coefficient=None):
        """Use an isenthalp or supply a psychrometric coefficient A (1/K)."""
        if isclose(wet, t, rel_tol=0, abs_tol=1e-10):
            return cls.from_rh(t, 1, p)
        if wet > t:
            raise ValueError("Wet bulb above dry bulb")
        if coefficient is None:
            return cls.from_h_t(cls.from_rh(wet, 1, p).h, t, p)
        if coefficient <= 0:
            raise ValueError("Positive psychrometer coefficient required")
        return cls(t, loading(ps(wet)-coefficient*p*(t-wet), p), p)

    def mix(self, other, share):
        """Adiabatic mixing. share is the fraction of dry air from other."""
        if self.p != other.p or not 0 <= share <= 1:
            raise ValueError("Check pressure and mixing fraction")
        return Air.from_h_x(self.h+share*(other.h-self.h),
                            self.x+share*(other.x-self.x), self.p)
