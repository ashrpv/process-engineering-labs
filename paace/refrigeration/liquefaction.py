"""Gas cycles. Temperatures in kelvin, Pa, kJ/kg, kWh/kg."""

from dataclasses import dataclass
from math import log

from CoolProp.CoolProp import PropsSI

from ..hydraulics.constants import KGF_CM2_TO_PA as AT


def h(t, p, gas="Air"):
    return PropsSI("H", "P", p, "T", t, gas)/1000


def liquid_h(p=AT, gas="Air"):
    return PropsSI("H", "P", p, "Q", 0, gas)/1000


def throttle(t, high, low, gas="Air"):
    """Outlet T after adiabatic throttling, no shaft work."""
    if not high > low > 0:
        raise ValueError("Check valve pressures")
    return PropsSI("T", "H", h(t, high, gas)*1000, "P", low, gas)


def isentropic_drop(t, high, low, gas="Air"):
    """Ideal enthalpy drop including expansion into the two-phase region."""
    if not high > low > 0:
        raise ValueError("Check expander pressures")
    s = PropsSI("S","T",t,"P",high,gas)
    return h(t, high, gas) - PropsSI("H","S",s,"P",low,gas)/1000


def compression_work(t, ratio, gas="Air", factor=1.69):
    """Isothermal ideal-gas work times a specified factor."""
    if t <= 0 or ratio < 1 or factor < 1:
        raise ValueError("Check compression inputs")
    r = PropsSI("GAS_CONSTANT",gas)/PropsSI("M",gas)/1000
    return factor*r*t*log(ratio)


@dataclass(frozen=True)
class Liquefaction:
    """On one kg of feed. Work is net kJ/kg, including any external chiller."""

    fraction: float
    work: float

    def __post_init__(self):
        if not 0 < self.fraction <= 1 or self.work <= 0:
            raise ValueError("Infeasible yield or work")

    @property
    def energy(self):
        """kWh per kg of liquid."""
        return self.work/(3600*self.fraction)


def linde(t, high, *, low=AT, gas="Air", loss=0, precool=None,
          chiller=None, factor=1.69):
    """Simple or precooled regenerative cycle. Chiller in kJ per kWh."""
    if not high > low > 0 or loss < 0:
        raise ValueError("Check pressures and losses")
    if (precool is None) != (chiller is None):
        raise ValueError("Supply both precooling temperature and chiller capacity")
    cold = t if precool is None else precool
    if precool is not None and (cold >= t or chiller <= 0):
        raise ValueError("Invalid precooling")
    return_h = h(cold, low, gas)
    cold_effect = return_h - h(cold, high, gas)
    y = (cold_effect-loss)/(return_h-liquid_h(low, gas))
    work = compression_work(t, high/low, gas, factor)
    if precool is not None:
        duty = h(t, high, gas)-h(cold, high, gas) - (1-y)*(h(t, low, gas)-return_h)
        if duty < 0:
            raise ValueError("Precooling duty must be nonnegative")
        work += 3600*duty/chiller
    return Liquefaction(y, work)


def recycle(t, high, middle, share, *, low=AT, loss=0):
    """Linde with pressure recycle. share goes to low pressure."""
    if not high > middle > low > 0 or not 0 < share <= 1 or loss < 0:
        raise ValueError("Check return pressure, share and losses")
    a,b,c = (h(t,p) for p in (low,middle,high))
    y = (b-c + share*(a-b)-loss)/(a-liquid_h(low))
    if y > share:
        raise ValueError("More liquid than low-pressure feed")
    work = compression_work(t, high/middle) + share*compression_work(t, middle/low)
    return Liquefaction(y, work)


def expander_cycle(t, high, inlet, outlet, share, efficiency, loss, *, recovery=.5, low=AT):
    """Claude or Heylandt. Outlet stream subsequently throttled to low.

    Efficiency and recovery are both fractions of the isentropic drop.
    The former affects refrigeration and the latter offsets shaft work.
    """
    if not (0 < low <= outlet < high and 0 < share < 1 and
            0 <= recovery <= efficiency <= 1 and loss >= 0 and 0 < inlet <= t):
        raise ValueError("Invalid expansion cycle")
    drop = isentropic_drop(inlet, high, outlet)
    q = h(t, low)-h(t, high) + share*efficiency*drop
    y = (q-loss)/(h(t, low)-liquid_h(low))
    if y > 1-share:
        raise ValueError("Not enough feed left for liquefaction")
    return Liquefaction(y, compression_work(t, high/low)-share*recovery*drop)
