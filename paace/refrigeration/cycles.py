"""Single-stage vapour compression. Pa, °C, kJ/kg, m³/kg, kW."""

from dataclasses import dataclass

from CoolProp.CoolProp import PropsSI

from ..hydraulics.constants import STANDARD_TEMPERATURE_K as T0
from ..mass_transfer.composition import vapor_pressure


def carnot(cold, hot):
    """Refrigeration COP, not heat pump COP."""
    if not -T0 < cold < hot:
        raise ValueError("Check reservoir temperatures")
    return (cold+T0)/(hot-cold)


@dataclass(frozen=True)
class Cycle:
    low: float
    high: float
    h1: float  # compressor suction
    h2: float  # isentropic discharge
    h3: float  # before valve, h4 = h3
    volume: float
    discharge: float

    def __post_init__(self):
        if not (0 < self.low < self.high and self.h3 < self.h1 < self.h2 and self.volume > 0):
            raise ValueError("Invalid refrigeration cycle")

    @property
    def ratio(self):
        return self.high/self.low

    @property
    def cooling(self):
        return self.h1-self.h3

    @property
    def work(self):
        return self.h2-self.h1

    @property
    def cop(self):
        return self.cooling/self.work

    @property
    def volumetric(self):
        return self.cooling/self.volume

    def suction(self, duty):
        """Actual volume rate at the suction port, m³/h, given cooling kW."""
        if duty < 0:
            raise ValueError("Negative duty")
        return 3600*duty/self.volumetric


def compression(fluid, cold, hot, liquid=None, *, wet=False):
    """Ideal compressor and throttling valve. Wet cycle ends on the dew line.

    cold and hot are saturation temperatures. liquid is the temperature
    after subcooling, not the temperature difference.
    """
    if cold >= hot or (liquid is not None and not cold <= liquid <= hot):
        raise ValueError("Check evaporation, condensation and subcooling")
    low, high = (vapor_pressure(fluid, t) for t in (cold, hot))
    if wet:
        s, h2 = PropsSI(["S","H"], "P", high, "Q", 1, fluid)
        h1, rho, quality = PropsSI(["H","D","Q"], "P", low, "S", s, fluid)
        if not 0 < quality <= 1:
            raise ValueError("No two-phase suction state")
        discharge = hot
    else:
        s, h1, rho = PropsSI(["S","H","D"], "P", low, "Q", 1, fluid)
        h2, temp = PropsSI(["H","T"], "P", high, "S", s, fluid)
        discharge = temp-T0
    if liquid is None or liquid == hot:
        h3 = PropsSI("H","P",high,"Q",0,fluid)
    else:
        h3 = PropsSI("H","P",high,"T",liquid+T0,fluid)
    return Cycle(low, high, h1/1000, h2/1000, h3/1000, 1/rho, discharge)


def drive_power(theoretical, indicated, mechanical, transmission, motor):
    """Power at motor input. Supply every efficiency, using 1 for an ideal link."""
    if theoretical < 0 or not all(0 < e <= 1 for e in (indicated, mechanical, transmission, motor)):
        raise ValueError("Invalid power or efficiency")
    return theoretical/(indicated*mechanical*transmission*motor)


def compare_cycles(fluid, cold, hot, liquid):
    """COP of the Carnot, wet, dry and subcooled cycles at fixed pressures."""
    wet = compression(fluid, cold, hot, wet=True)
    dry = compression(fluid, cold, hot)
    sub = compression(fluid, cold, hot, liquid)
    return carnot(cold, hot), wet.cop, dry.cop, sub.cop


def isentropic_work(fluid, cycle):
    """Independent check via the integral of v dp in kJ/kg at constant s."""
    from scipy.integrate import quad

    s = PropsSI("S", "P", cycle.low, "H", cycle.h1*1000, fluid)
    integral, _ = quad(lambda p: 1/PropsSI("D", "P", p, "S", s, fluid),
                       cycle.low, cycle.high)
    return integral/1000
