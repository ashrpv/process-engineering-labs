"""Pumps and fans. Use m, m³/s, rpm and W unless otherwise specified."""

from ..hydraulics.geometry import area
from ..hydraulics.network import operating_points


def installed_power_range(power, *, factors):
    """Required W from input W and lower/upper service factors for the drive."""
    low, high = factors
    if power <= 0 or not 1 <= low <= high:
        raise ValueError("Require positive power and 1 <= low <= high")
    return power * low, power * high


def cavitation_margin(flow, rpm):
    """Centrifugal pump, empirical head allowance in m."""
    if flow <= 0 or rpm <= 0:
        raise ValueError("Require positive flow and speed")
    return 0.00125 * (flow * rpm**2)**0.67


def piston_flow(diameter, stroke, rpm, delivery=1, *, rod=None):
    """Delivered m³/s. Supply a rod diameter for double action."""
    if stroke <= 0 or rpm <= 0 or not 0 <= delivery <= 1:
        raise ValueError("Check stroke, speed and delivery coefficient")
    section = area(diameter)
    if rod is not None:
        if not 0 <= rod < diameter:
            raise ValueError("Rod must be smaller than the piston")
        section = 2*section - (area(rod) if rod else 0)
    return section * stroke * rpm / 60 * delivery


def affinity(flow, head, power, speed_ratio):
    """Homologous operating conditions, head or pressure, same units."""
    if speed_ratio <= 0:
        raise ValueError("Speed ratio must be positive")
    return flow*speed_ratio, head*speed_ratio**2, power*speed_ratio**3


def speed_for_duty(curve, rpm, flow, pressure):
    """Find rpm at a given duty by intersecting the similarity parabola.

    Use the same units for the measured and requested flow and pressure.
    """
    if min(rpm, flow, pressure) <= 0:
        raise ValueError("Require positive speed, flow and pressure")
    points = operating_points(curve, 0, pressure/flow**2)
    positive = [q for q, _ in points if q > 0]
    if len(positive) != 1:
        raise ValueError("Need one positive reference point on the measured curve")
    return rpm * flow / positive[0]
