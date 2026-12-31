"""Reading local sections of logarithmic reference charts."""

from math import exp, isclose, log

from ..hydraulics.correlations import interpolate


def log_read(x, points):
    """Piecewise linear reading on log-log paper, without extrapolation."""
    points = list(points)
    if len(points) < 2 or any(a >= b for (a, _), (b, _) in zip(points, points[1:])):
        raise ValueError("Supply at least two readings in increasing order")
    if x <= 0 or any(min(a, b) <= 0 for a, b in points):
        raise ValueError("Logarithmic axes require positive values")
    # Avoid rejecting endpoints after a diameter → Ar → diameter round trip.
    for a, b in points:
        if isclose(x, a, rel_tol=1e-13):
            return b
    if not points[0][0] <= x <= points[-1][0]:
        raise ValueError(f"{x} outside chart range [{points[0][0]}, {points[-1][0]}]")
    return exp(interpolate(log(x), [(log(a), log(b)) for a, b in points]))
