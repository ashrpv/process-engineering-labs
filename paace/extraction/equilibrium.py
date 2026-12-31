"""Ternary tie lines and lever rule. Order of components: carrier, solute, solvent."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq


def wet(x, z):
    """x=B/(A+B), z=S/(A+B) → wet fractions."""
    if not (0 <= x <= 1 and z >= 0):
        raise ValueError("Invalid solvent-free coordinates")
    return np.array([1-x, x, z])/(1+z)


def dry(amounts):
    """Accept wet fractions, percentages or masses."""
    a, b, s = amounts
    if min(a, b, s) < 0 or a+b <= 0:
        raise ValueError("Need a positive amount of solute or carrier")
    return b/(a+b), s/(a+b)


def crossings(f, grid):
    """Isolate simple intersections, separating branches at the supplied knots."""
    values = [f(t) for t in grid]
    roots = [t for t, v in zip(grid, values) if abs(v) < 1e-12]
    for a, b, u, v in zip(grid, grid[1:], values, values[1:]):
        if u*v < 0 and min(abs(u), abs(v)) >= 1e-12:
            roots.append(brentq(f, a, b, xtol=1e-14))
    return sorted(roots)


class Ties:
    """Parameterize both coexistence branches by the raffinate coordinate X.

    Interpolate paired endpoints in the specified diagram, never past its
    last tie. For wet data the parameter is a knot label and need not equal
    the interpolated X. Use at_x() to invert the actual raffinate branch.
    """

    @classmethod
    def from_yields(cls, points, *, wet_basis, smooth=False):
        """Build tie lines from (X, Y-X, dry yield of R, dry yield of E).

        A yield is the solvent-free mass divided by the original layer mass.
        Choose wet_basis=True to interpolate wet compositions or False to
        interpolate (X, z, Y, Z) directly. These give the same measured ties
        but need not give the same intermediate solutions.
        """
        rows = []
        for x, gain, r, e in points:
            if not (0 < r <= 1 and 0 < e <= 1):
                raise ValueError("Dry yields must be in (0, 1]")
            y, z, big_z = x+gain, (1-r)/r, (1-e)/e
            if wet_basis:
                rows.append((*wet(x, z), *wet(y, big_z)))
            else:
                rows.append((x, z, y, big_z))
        if len(rows) < 2:
            raise ValueError("Need at least two tie lines")
        return cls(rows, smooth=smooth)

    def __init__(self, rows, *, smooth=False):
        data = np.asarray(rows, dtype=float)
        self.wet_basis = data.shape[1] == 6
        if self.wet_basis:
            pairs = data.reshape(-1, 2, 3)
            if np.any(pairs < 0) or np.any(pairs[:, :, :2].sum(axis=2) <= 0):
                raise ValueError("Invalid wet phases")
            data = (pairs/pairs.sum(axis=2, keepdims=True)).reshape(-1, 6)
            self.grid = np.array([dry(row[:3])[0] for row in data])
        else:
            if (data.shape[1] != 4 or np.any(data < 0) or np.any(data[:, ::2] > 1)):
                raise ValueError("Expected (X,z,Y,Z) or two (A,B,S) triples")
            self.grid = data[:, 0]
        if len(data) < 2 or not np.all(np.diff(self.grid) > 0):
            raise ValueError("Sort tie lines by increasing X")
        self.data = data
        self.spline = PchipInterpolator(self.grid, data) if smooth else None

    def __call__(self, t):
        """One tie line in (X, z, Y, Z)."""
        if not self.grid[0] <= t <= self.grid[-1]:
            raise ValueError("Outside available tie lines")
        row = (self.spline(t) if self.spline is not None
               else [np.interp(t, self.grid, col) for col in self.data.T])
        if self.wet_basis:
            return (*dry(row[:3]), *dry(row[3:]))
        return tuple(row)

    def at_x(self, x):
        """Tie through a raffinate point of specified solvent-free composition."""
        # Converting fractions to wet masses and back can round an endpoint
        # by a few ulps and leave the inverse root just outside its bracket.
        for endpoint in self.grid[[0, -1]]:
            if abs(x-endpoint) <= 8*np.spacing(endpoint):
                return self(endpoint)
        return self(brentq(lambda t: self(t)[0]-x, *self.grid[[0, -1]]))

    def at_y(self, y):
        """All ties through Y. Multiple roots are possible near a fold."""
        return [self(t) for t in crossings(lambda u: self(u)[2]-y, self.grid)]

    def split(self, amounts):
        """Return equilibrium wet component masses (raffinate, extract)."""
        x0, z0 = dry(amounts)
        base = sum(amounts[:2])

        def determinant(t):
            x, z, y, big_z = self(t)
            return (x0-x)*(big_z-z)-(z0-z)*(y-x)

        solutions = []
        for t in crossings(determinant, self.grid):
            x, z, y, big_z = self(t)
            if big_z <= z:
                raise ValueError("Expected a solvent-rich extract")
            f = (z0-z)/(big_z-z)
            if -1e-10 <= f <= 1+1e-10:
                f = min(1., max(0., f))
                solutions.append((base*(1-f)*(1+z)*wet(x,z), base*f*(1+big_z)*wet(y,big_z)))
        if len(solutions) != 1:
            raise ValueError("No unique split on the tabulated two-phase region")
        return solutions[0]
