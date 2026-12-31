"""Countercurrent absorption on solute-free mass or molar bases, dilute equilibrium or tabulated equilibrium."""

from dataclasses import dataclass
from math import ceil, log1p, pi, sqrt

from ..heat_transfer.exchange import lmtd
from ..hydraulics.correlations import interpolate


@dataclass(frozen=True)
class OperatingLine:
    """Ratios per unit of pure solvent or inert gas, with consistent units.

    Liquid enters at the top, gas enters at the bottom. Constant carrier flows.
    """

    y_bottom: float
    y_top: float
    x_top: float
    x_bottom: float

    def __post_init__(self):
        if not (0 <= self.y_top < self.y_bottom and 0 <= self.x_top < self.x_bottom):
            raise ValueError("Check terminal concentrations for absorption")

    @classmethod
    def from_excess(cls, y_bottom, recovery, x_limit, excess, x_top=0):
        """Use L/L_min when the limiting equilibrium contact is at the bottom."""
        if excess <= 1 or not 0 < recovery < 1:
            raise ValueError("Require finite excess and recovery between zero and one")
        return cls(y_bottom, y_bottom*(1-recovery), x_top, x_top+(x_limit-x_top)/excess)

    @property
    def change(self):
        return self.y_bottom-self.y_top

    @property
    def slope(self):
        """Solvent flow divided by inert gas flow."""
        return self.change/(self.x_bottom-self.x_top)

    def gas(self, x):
        return self.y_top+self.slope*(x-self.x_top)

    def liquid(self, y):
        return self.x_top+(y-self.y_top)/self.slope

    def forces(self, m):
        """Top and bottom driving forces on the gas basis, equilibrium Y* = mX."""
        top, bottom = self.y_top-m*self.x_top, self.y_bottom-m*self.x_bottom
        if min(m, top, bottom) <= 0:
            raise ValueError("Invalid slope, equilibrium pinch or crossing")
        return top, bottom

    def ntu(self, m):
        """Overall gas transfer units for the straight equilibrium line Y* = mX."""
        return self.change/lmtd(*self.forces(m))

    def tabulated_ntu(self, points):
        """Exact integral for piecewise linear equilibrium in X, Y*."""
        points = list(points)
        xs = [self.x_top, *(x for x, _ in points if self.x_top < x < self.x_bottom),
              self.x_bottom]
        gaps = [self.gas(x)-interpolate(x, points) for x in xs]
        if min(gaps) <= 0:
            raise ValueError("Equilibrium pinch or crossing")
        return sum(self.slope*(b-a)/lmtd(u, v)
                   for a, b, u, v in zip(xs, xs[1:], gaps, gaps[1:]))

    def midpoint_ntu(self, equilibrium, intervals=1000):
        """Numerical cross-check for a callable Y* = f(X)."""
        if not isinstance(intervals, int) or intervals < 1:
            raise ValueError("Positive integer number of intervals required")
        for x in (self.x_top, self.x_bottom):
            if self.gas(x) <= equilibrium(x):
                raise ValueError("Check endpoint driving forces")
        dy = self.change/intervals
        total = 0.
        for i in range(intervals):
            y = self.y_top+(i+.5)*dy
            gap = y-equilibrium(self.liquid(y))
            if gap <= 0:
                raise ValueError("Equilibrium pinch or crossing")
            total += dy/gap
        return total

    def stages(self, m):
        """Fractional theoretical stages, sum of the equilibrium staircase."""
        top, _ = self.forces(m)
        delta = self.slope/m-1
        if delta == 0:
            return self.change/top
        return log1p(delta*self.change/((1+delta)*top))/log1p(delta)

    def staircase(self, m):
        """Coordinates for the McCabe–Thiele staircase, including last full step."""
        x, y = self.x_top, self.y_top
        path = [(x, y)]
        for _ in range(ceil(self.stages(m)-1e-12)):
            x = y/m
            path.append((x, y))
            y = self.gas(x)
            path.append((x, y))
        return path


def ideal_diameter(volume_rate, speed):
    """Volume flow in m³/s, superficial speed in m/s, diameter in m."""
    if min(volume_rate, speed) <= 0:
        raise ValueError("Positive gas flow and speed required")
    return sqrt(4*volume_rate/(pi*speed))


def tray_section(stages, efficiency, spacing):
    """Number of installed trays and height between first and last.

    Pass fractional stages or explicitly round up first for a conservative design.
    """
    if not 0 < efficiency <= 1 or min(stages, spacing) <= 0:
        raise ValueError("Check tray count, efficiency and spacing")
    trays = max(1, ceil(stages/efficiency-1e-12))
    return trays, (trays-1)*spacing


def htu(flow, coefficient, section, specific_area, wetting=1):
    """Height of a transfer unit in m. Use matching flow and K bases."""
    if not 0 < wetting <= 1 or min(flow, coefficient, section, specific_area) <= 0:
        raise ValueError("Check carrier flow, coefficient and active area")
    return flow/(coefficient*section*specific_area*wetting)
