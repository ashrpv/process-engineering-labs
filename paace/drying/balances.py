"""Drying and steam coils. kg/h, °C, kW, Pa absolute."""

from math import log

from scipy.optimize import brentq

from ..evaporation.balances import concentrate, steam_rate
from ..heat_transfer.exchange import lmtd, required_area
from ..heat_transfer.phases import saturation
from .air import Air


def moisture(initial, final, *, feed=None, product=None, dry=None, water=None):
    """Wet-basis fractions, one known flow. Return feed, product and vapor."""
    if not 0 <= final < initial < 1:
        raise ValueError("Check wet-basis moisture fractions")
    if dry is not None:
        if feed is not None:
            raise ValueError("Specify only one mass flow")
        feed = dry/(1-initial)
    return concentrate(1-initial, 1-final, feed=feed, product=product, vapor=water)


def drying_time(initial, critical, equilibrium, final, rate):
    """Constant rate followed by linear falling rate. Dry basis throughout."""
    if not initial >= critical > equilibrium >= 0 or rate <= 0 or not equilibrium < final <= initial:
        raise ValueError("Check drying range and rate")
    if final >= critical:
        return (initial-final)/rate
    span = critical-equilibrium
    return (initial-critical + span*log(span/(final-equilibrium)))/rate


def dry_flow(water, start, end):
    """Fresh dry gas, from moisture removal."""
    if water <= 0 or end.x <= start.x:
        raise ValueError("Expected evaporation and increasing humidity")
    return water/(end.x-start.x)


def load(flow, start, end):
    """Enthalpy increase in kW at fixed dry-air flow in kg/h."""
    return flow*(end.h-start.h)/3600


def heated(start, flow, power):
    """Constant humidity ratio across a coil."""
    if flow <= 0 or power < 0:
        raise ValueError("Check flow and heating duty")
    return Air.from_h_x(start.h+power*3600/flow, start.x, start.p)


def coil(power, start, end, pressure, moisture=0, coefficient=None):
    """Condensing steam. Return kg/h, log mean ΔT and optional area in m²."""
    steam = saturation(pressure)
    if not start.t <= end.t < steam.temperature or abs(start.x-end.x) > 1e-9:
        raise ValueError("Need sensible heating with a positive terminal approach")
    delta = lmtd(steam.temperature-start.t, steam.temperature-end.t)
    area = required_area(1000*power, coefficient, delta) if coefficient is not None else None
    return steam_rate(1000*power, steam.latent, moisture), delta, area


def other_gap(mean, known):
    """Invert the logarithmic mean for either positive terminal difference."""
    if min(mean, known) <= 0:
        raise ValueError("Positive differences required")
    if known == mean:
        return known
    high = max(mean, known)
    while lmtd(high, known) < mean:
        high *= 2
    return brentq(lambda x: lmtd(x, known)-mean, 0, high)


def reheat_path(start, temperature, rh, count):
    """Alternating sensible heating and isenthalpic drying to a common RH."""
    if not isinstance(count, int) or count < 1:
        raise ValueError("Expected at least one zone")
    path = [start]
    for _ in range(count):
        hot = Air(temperature, path[-1].x, start.p)
        if hot.t <= path[-1].t or hot.rh >= rh:
            raise ValueError("No heating or evaporation in this zone")
        path.extend([hot, Air.from_h_rh(hot.h, rh, start.p)])
    return path
