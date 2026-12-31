"""Countercurrent washing of solids with pure solvent. Mass or volume basis."""

from math import expm1, log, log1p

from scipy.optimize import brentq


def geometric(a, n):
    """1 + a + ... + a**(n-1), with the continuous limit at unity."""
    if a <= 0 or n <= 0:
        raise ValueError("Check ratio and stage count")
    return n if a == 1 else expm1(n*log(a))/(a-1)


def profile(solute, inlet, held, fresh, n):
    """Return solute/solvent ratios, from the product end to the washed solids.

    Fixed amount of solvent retained, including the last contact. inlet
    is the solvent accompanying the feed. n includes the feed contact.
    """
    product = inlet+fresh-held
    if (min(solute, held, fresh, product) <= 0 or inlet < 0
            or not isinstance(n, int) or n < 1):
        raise ValueError("Invalid balance or number of stages")
    a = fresh/held
    last = solute/(held+product*geometric(a,n))
    return [last*geometric(a,i) for i in range(n,0,-1)]


def wash_design(solute, inlet, held, recovery, strength):
    """Return required fresh solvent and fractional ideal stage count.

    strength is mass fraction in clear product, held is retained solvent.
    """
    if not (0 < recovery < 1 and 0 < strength < 1 and min(solute,held) > 0 and inlet >= 0):
        raise ValueError("Invalid design target")
    product = solute*recovery*(1-strength)/strength
    fresh = product+held-inlet
    a = fresh/held
    target = held*recovery/((1-recovery)*product)
    if a <= 0 or target < 1 or 1+(a-1)*target <= 0:
        raise ValueError("Infeasible wash design")
    n = target if a == 1 else log1p((a-1)*target)/log(a)
    return fresh,n


def variable_profile(held, last, fresh, maximum, n):
    """Return wet mass fractions. held(w) is kg *solution* with solids.

    Starting with the specified last-stage concentration, solve successive
    tail balances. Restrict each root to the measured retention range.
    """
    if not (0 < last <= maximum < 1 and fresh > 0 and isinstance(n,int) and n >= 1):
        raise ValueError("Check tail concentration, fresh solvent and count")
    tail = held(last)
    loss = tail*last
    values = [last]
    for _ in range(n-1):
        w = values[-1]
        rhs = loss+(fresh-tail)*w
        values.append(brentq(lambda u: held(u)*(u-w)-rhs, w, maximum))
    return values[::-1]


def variable_wash(held, solute, inlet, fresh, n, bracket, maximum):
    """Solve n countercurrent stages at fixed wash rate by shooting on tail w.

    held(w) returns retained solution mass, inlet is water in the feed.
    bracket limits the trial final concentrations. Use the same units for
    all four masses. Both exit streams of an ideal stage have the same w.
    """
    if (solute <= 0 or fresh <= 0 or inlet < 0 or not isinstance(n, int) or n < 1
            or not 0 <= bracket[0] < bracket[1] <= maximum < 1):
        raise ValueError("Check feed, bracket and stage count")

    def residual(last):
        tail = held(last)
        product = solute+inlet+fresh-tail
        loss = tail*last
        if product <= 0 or tail <= 0:
            raise ValueError("Invalid terminal flows")
        w = (solute-loss)/product
        for _ in range(n-1):
            if w <= 0:
                return w-last
            if w > maximum or held(w)+fresh <= tail:
                raise ValueError("Trial outside measured range or invalid flow")
            w = (held(w)*w-loss)/(held(w)+fresh-tail)
        return w-last

    last = brentq(residual, *bracket, xtol=1e-14)
    return variable_profile(held, last, fresh, maximum, n)
