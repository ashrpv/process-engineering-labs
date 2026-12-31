"""Operating lines, McCabe–Thiele steps and heat balances."""

from dataclasses import dataclass

from scipy.optimize import brentq


def products(feed, xf, xd, xw):
    """Return D, W on the basis of the feed and fractions."""
    if feed <= 0 or not 0 <= xw < xf < xd <= 1:
        raise ValueError("Check feed and product specifications")
    d = feed*(xf-xw)/(xd-xw)
    return d, feed-d


def minimum_reflux(xf, xd, yf):
    """Minimum reflux for a pinch at saturated liquid feed."""
    if not 0 <= xf < yf <= xd <= 1:
        raise ValueError("Check feed pinch and distillate")
    return (xd-yf)/(yf-xf)


@dataclass(frozen=True)
class Column:
    """Saturated liquid feed, total condenser. Set xf=xw for batch operation."""

    xd: float
    xf: float
    xw: float
    reflux: float

    def __post_init__(self):
        if not 0 <= self.xw <= self.xf < self.xd <= 1 or self.reflux < 0:
            raise ValueError("Check column specification")

    @classmethod
    def from_lines(cls, a, b, c, d):
        """Reconstruct from y=a*x+b and y=c*x+d."""
        if not 0 <= a < 1 < c:
            raise ValueError("Invalid operating slopes")
        return cls(b/(1-a), (b-d)/(c-a), d/(1-c), a/(1-a))

    def upper(self, x):
        return (self.reflux*x+self.xd)/(self.reflux+1)

    def __call__(self, x):
        if x >= self.xf or self.xf == self.xw:
            return self.upper(x)
        return self.xw+(x-self.xw)*(self.upper(self.xf)-self.xw)/(self.xf-self.xw)

    def kinetic(self, x, eq, efficiency):
        eta = efficiency(x)
        if not 0 < eta <= 1:
            raise ValueError("Check tray efficiency")
        return self(x)+eta*(eq(x)-self(x))

    def steps(self, eq, efficiency=lambda x: 1., limit=500):
        """Return fractional stages and path, crossing xw on the last step.

        Monotone equilibrium/kinetic curve required. Interpolate the last
        horizontal segment. Stop at a pinch instead of counting indefinitely.
        """
        x = y = self.xd
        path = [(x, y)]
        for i in range(limit):
            if self.kinetic(x, eq, efficiency) <= y+1e-12:
                raise ValueError("Pinch or insufficient reflux")
            new = brentq(lambda t: self.kinetic(t, eq, efficiency)-y, 0., x)
            path.append((new, y))
            if new <= self.xw+1e-12:
                return i+min(1., (x-self.xw)/(x-new)), path
            x, y = new, self(new)
            path.append((x, y))
        raise ValueError("Exceeded stage limit")


def column_duties(d, w, reflux, latent, hf, hd, hw, loss=0):
    """kg/h and J/kg → condenser and reboiler W.

    Enthalpies of the three liquids must share the same reference.
    loss is relative to useful heat.
    """
    if min(d, w, latent) <= 0 or min(reflux, loss) < 0:
        raise ValueError("Check flows, latent heat, reflux and losses")
    condenser = d*(1+reflux)*latent/3600
    useful = condenser+(d*(hd-hf)+w*(hw-hf))/3600
    return condenser, useful*(1+loss)
