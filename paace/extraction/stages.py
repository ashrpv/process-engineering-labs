"""Equilibrium contacts on ternary and constant-carrier diagrams."""

from dataclasses import dataclass

from scipy.optimize import brentq

from .equilibrium import crossings


def crossflow(eq, initial, fresh, carrier_ratio, target, lower=0, limit=200):
    """Successive contacts with fresh solvent. Return [(x_i, y_i), ...]."""
    if not (initial > target >= lower and carrier_ratio > 0 and eq(target) > fresh):
        raise ValueError("Invalid or unattainable washing target")
    contacts = []
    x = initial
    for _ in range(limit):
        old = x
        x = brentq(lambda u: eq(u)-fresh-carrier_ratio*(old-u), lower, old)
        contacts.append((x, eq(x)))
        if x <= target+1e-12:
            return contacts
    raise ValueError("Exceeded wash limit")


def countercurrent(eq, xf, xr, ys, slope, lower=0, limit=200):
    """Constant carriers. Step from rich end to first X <= xr."""
    if not xf > xr >= lower or slope <= 0:
        raise ValueError("Invalid concentrations or carrier ratio")
    path = [(xf, ys+slope*(xf-xr))]
    x = xf
    for _ in range(limit):
        y = path[-1][1]
        if eq(x) <= y+1e-12:
            raise ValueError("Pinch or insufficient solvent")
        x = brentq(lambda u: eq(u)-y, lower, x)
        path.append((x,y))
        if x <= xr+1e-12:
            return path
        path.append((x,ys+slope*(x-xr)))
    raise ValueError("Exceeded stage limit")


def pinch(ties, xf, ye):
    """Extend the equilibrium tie through dry feed to X=ye."""
    def intercept(t):
        x,z,y,big_z = ties(t)
        return (xf-x)*(big_z-z)+z*(y-x)
    roots = crossings(intercept, ties.grid)
    if len(roots) != 1:
        raise ValueError("Need one limiting tie at feed")
    x,z,y,big_z = ties(roots[0])
    if not x < y < ye:
        raise ValueError("Feed pinch does not require extract recycle")
    return z+(big_z-z)*(ye-x)/(y-x)


@dataclass(frozen=True)
class Poles:
    """Upper and lower difference points for a solvent-free feed."""
    xf: float
    xr: float
    ye: float
    top: float  # Z of the upper pole

    def __post_init__(self):
        if not (0 <= self.xr < self.xf < self.ye <= 1 and self.top > 0):
            raise ValueError("Check product and feed coordinates")

    @property
    def bottom(self):
        return self.top*(self.xr-self.xf)/(self.ye-self.xf)

    def extract(self, feed):
        """Solvent-free extract product (before recycle is added)."""
        return feed*(self.xf-self.xr)/(self.ye-self.xr)

    def next_tie(self, ties, x, z):
        """Intersect the pole ray through (x,z) with the extract boundary."""
        upper = z < (x-self.xf)*self.top/(self.ye-self.xf)
        xp, zp = (self.ye, self.top) if upper else (self.xr, self.bottom)

        def difference(t):
            _, _, y, big_z = ties(t)
            return (y-x)*(zp-z)-(big_z-z)*(xp-x)

        candidates = [ties(t) for t in crossings(difference, ties.grid)]
        # Along either operating ray the extract is richer than the raffinate.
        valid = [row for row in candidates if row[2] >= x-1e-12 and row[0] < x-1e-12
                 and (not upper or row[3] < zp)]
        if len(valid) != 1:
            raise ValueError("No unique forward contact. Check pinch and tie-line range")
        return valid[0]

    def stages(self, ties, limit=200):
        """Follow the richer-solvent branch, returning the equilibrium chords."""
        first = ties.at_y(self.ye)
        if not first:
            raise ValueError("Extract specification outside tabulated binodal")
        result = []
        current = max(first, key=lambda row: row[3])
        for i in range(limit):
            if i:
                current = self.next_tie(ties, *current[:2])
            result.append(current)
            if current[0] <= self.xr+1e-12:
                return result
        raise ValueError("Exceeded stage limit")


def full_recycle(ties, ye, xr, limit=200):
    """At total return rays are vertical, Y_next = X_previous."""
    stages = []
    for _ in range(limit):
        (row,) = ties.at_y(ye)
        stages.append(row)
        if row[0] <= xr+1e-12:
            return stages
        if row[0] >= ye:
            raise ValueError("Pinch at total return")
        ye = row[0]
    raise ValueError("Exceeded stage limit")
