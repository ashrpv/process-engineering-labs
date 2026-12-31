"""Vapor equilibrium. Mole fractions unless indicated, any common pressure unit."""

from math import exp, isclose

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from ..heat_transfer.exchange import lmtd


def mean_mass(x, light, heavy):
    """Mixture molar mass from mole fraction of the first component."""
    if not 0 <= x <= 1 or min(light, heavy) <= 0:
        raise ValueError("Check fraction and molar masses")
    return x*light+(1-x)*heavy


def mass(x, light, heavy):
    return x*light/mean_mass(x, light, heavy)


def mole(w, light, heavy):
    return w*heavy/mean_mass(w, heavy, light)


def steam_per_kg(total, pure, phi, molar_mass):
    """Steam leaving per kg of organic compound. Molar masses in kg/kmol."""
    if not 0 < pure < total or not 0 < phi <= 1 or molar_mass <= 0:
        raise ValueError("Check pressure, saturation and molar mass")
    return 18*(total-pure)/(molar_mass*pure*phi)


def bubble(x, pressures):
    """Raoult bubble pressure and normalized vapor fractions at fixed T."""
    if (len(x) != len(pressures) or min(x) < 0 or min(pressures) <= 0
            or not isclose(sum(x), 1.)):
        raise ValueError("Check composition and vapor pressures")
    partial = [a*p for a, p in zip(x, pressures)]
    total = sum(partial)
    return total, tuple(p/total for p in partial)


def binary_at_pressure(total, p1, p2):
    """Return x1, y1 if two phases can coexist, including pure endpoints."""
    if p1 == p2 or not 0 < min(p1, p2) <= total <= max(p1, p2):
        raise ValueError("No unique two-phase composition")
    x = (total-p2)/(p1-p2)
    return x, x*p1/total


class Equilibrium:
    """Increasing y*(x) from a table. Linear chords or monotone cubic."""

    def __init__(self, x, y, *, smooth=False):
        self.x, self.y = np.array(x, float), np.array(y, float)
        if (len(x) != len(y) or len(x) < 2 or
                any(not (0 <= a[0] < a[-1] <= 1 and np.all(np.diff(a) > 0))
                    for a in (self.x, self.y))):
            raise ValueError("Expected strictly increasing paired fractions")
        self.spline = PchipInterpolator(x, y, extrapolate=False) if smooth else None

    def __call__(self, x):
        if not self.x[0] <= x <= self.x[-1]:
            raise ValueError("Out of range")
        return float(self.spline(x) if self.spline is not None
                     else np.interp(x, self.x, self.y))

    def liquid(self, y):
        return brentq(lambda x: self(x)-y, self.x[0], self.x[-1])

    def rayleigh(self, feed, initial, final):
        """Return log ratio, residue, distillate, average xD.

        Amounts and equilibrium data must use the same basis.
        """
        if not (feed > 0 and final < initial):
            raise ValueError("Check Rayleigh limits")
        grid = [final, *(x for x in self.x if final < x < initial), initial]
        gaps = [self(x)-x for x in grid]
        if min(gaps) <= 0:
            raise ValueError("Equilibrium pinch")
        if self.spline is None:
            integral = sum((b-a)/lmtd(u, v)
                           for a, b, u, v in zip(grid, grid[1:], gaps, gaps[1:]))
        else:
            def integrand(x):
                if self(x) <= x:
                    raise ValueError("Equilibrium pinch")
                return 1/(self(x)-x)
            integral = quad(integrand, final, initial, points=grid)[0]
        residue = feed*exp(-integral)
        distillate = feed-residue
        return integral, residue, distillate, (feed*initial-residue*final)/distillate
