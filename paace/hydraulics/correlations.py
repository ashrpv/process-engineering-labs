"""Interpolation of user-supplied measurements, without extrapolating tables."""

from math import log, exp, log10


def interpolate(x, points):
    """Linear interpolation between consecutive (x, y) pairs, no extrapolation."""
    if len(points) < 2 or any(a[0] >= b[0] for a, b in zip(points, points[1:])):
        raise ValueError("Provide at least two points with strictly increasing x")
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    raise ValueError(f"{x} outside [{points[0][0]}, {points[-1][0]}]")


def viscosity_by_reference(t, first, second, reference, *, log_scale=True):
    """Linearity rule. All (°C, viscosity) pairs must use the same units.

    Use a monotone decreasing reference curve. Between its nodes interpolate
    log(mu), or mu itself if log_scale=False. Only the linear temperature
    correspondence can be extrapolated.
    Return the equivalent reference temperature and estimated viscosity.
    """
    t1, mu1 = first
    t2, mu2 = second
    if t1 == t2:
        raise ValueError("Two different calibration temperatures are required")
    reference = list(reference)
    if min(mu1, mu2) <= 0 or any(mu <= 0 for _, mu in reference):
        raise ValueError("Viscosities must be positive")
    curve = [(temp, log(mu) if log_scale else mu) for temp, mu in reference]
    inverse = [(value, temp) for temp, value in reversed(curve)]
    theta1 = interpolate(log(mu1) if log_scale else mu1, inverse)
    theta2 = interpolate(log(mu2) if log_scale else mu2, inverse)
    theta = theta1 + (theta2 - theta1) * (t - t1) / (t2 - t1)
    value = interpolate(theta, curve)
    return theta, exp(value) if log_scale else value


def critical_re_coil(diameter, coil_diameter, *, points):
    """Read critical Re from supplied (tube ID / coil diameter, Re) pairs."""
    if not 0 < diameter < coil_diameter:
        raise ValueError("Check tube and coil diameters")
    return interpolate(diameter / coil_diameter, points)


def mean_to_centerline(re_axis, *, points):
    """Interpolate mean/axis speed against log Re from (Re, ratio) pairs."""
    if re_axis <= 0 or any(re <= 0 or not 0 < v <= 1 for re, v in points):
        raise ValueError("Require positive Re and velocity ratios in (0, 1]")
    return interpolate(log10(re_axis), [(log10(re), v) for re, v in points])


def straight_valve_zeta(diameter_mm, re, *, sizes, correction=None):
    """Read (mm, loss coefficient) and optionally multiply by a (Re, factor) curve.

    Each sequence must cover the query. Use correction=None only when the
    supplied size curve is already appropriate for the operating regime.
    """
    if min(diameter_mm, re) <= 0 or any(d <= 0 or z < 0 for d, z in sizes):
        raise ValueError("Require positive sizes and Re and nonnegative loss")
    value = interpolate(diameter_mm, sizes)
    if correction is None:
        return value
    if any(r <= 0 or k <= 0 for r, k in correction):
        raise ValueError("Reynolds numbers and multipliers must be positive")
    return value * interpolate(re, correction)
