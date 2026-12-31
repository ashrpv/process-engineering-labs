"""Pump and system curves. Use a single flow unit for both curves."""

from math import copysign, isclose, sqrt

from .constants import GRAVITY
from .geometry import area


def system_curve(diameter, length, factor, rho, lift, back_pressure, *, zeta=0):
    """Return H₀ and k for H = H₀ + k Q², H in m, Q in m³/s.

    Constant Darcy factor. The final kinetic head is included once. Use
    equivalent length or explicit zeta for each fitting, never both.
    """
    static = lift + back_pressure / (rho * GRAVITY)
    k = (1 + factor * length / diameter + zeta) / (2 * GRAVITY * area(diameter)**2)
    return static, k


def operating_points(curve, static, k):
    """All intersections of a measured curve and static + k*q².

    Head (m) and pressure (Pa) curves are both allowed. Keep flow units
    consistent with k. Linear segments may rise, e.g. near shutoff.
    No extrapolation or stability assumption is made.
    """
    if k <= 0 or len(curve) < 2 or curve[0][0] < 0:
        raise ValueError("Require positive k and at least two nonnegative flows")
    result = []
    for (q0, h0), (q1, h1) in zip(curve, curve[1:]):
        if q1 <= q0:
            raise ValueError("Flows must increase strictly")
        # k*q² - slope*q + c = 0. Compute the smaller root via the product.
        slope = (h1 - h0) / (q1 - q0)
        c = static - h0 + slope*q0
        disc = slope**2 - 4*k*c
        if disc < 0 and not isclose(slope**2, 4*k*c, rel_tol=1e-13):
            continue
        a = (slope + copysign(sqrt(max(0, disc)), slope)) / 2
        roots = sorted((a/k, c/a)) if a else [0.0]
        for q in roots:
            if isclose(q, q0, rel_tol=1e-12):
                q = q0
            elif isclose(q, q1, rel_tol=1e-12):
                q = q1
            if q0 <= q <= q1 and (not result or not isclose(q, result[-1][0], rel_tol=1e-12)):
                result.append((q, static + k*q**2))
    return result


def operating_point(pump, static, k):
    """Unique operating point for a non-increasing pump characteristic."""
    if any(b[1] > a[1] for a, b in zip(pump, pump[1:])):
        raise ValueError("Use operating_points for a non-monotone curve")
    points = operating_points(pump, static, k)
    if not points:
        raise ValueError("No operating point within the tabulated range")
    return points[0]
