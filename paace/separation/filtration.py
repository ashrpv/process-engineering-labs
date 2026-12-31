"""Suspension balances, constant-pressure filtration and cake washing."""

from math import log, sqrt


def suspension_density(x, solid, liquid):
    """Density from solids mass fraction x, assuming additive phase volumes."""
    if not 0 <= x <= 1 or min(solid, liquid) <= 0:
        raise ValueError("Invalid fraction or density")
    return 1 / (x / solid + (1 - x) / liquid)


def dry_mass(filtrate_mass, x, moisture):
    """Retained solids in kg for complete capture and liquid-free solids basis."""
    if filtrate_mass < 0 or not 0 <= moisture < 1 or not 0 < x < 1 - moisture:
        raise ValueError("Cake must be richer in solids than the feed")
    return filtrate_mass / (1 / x - 1 / (1 - moisture))


def press_wash_time(time, filtrate, wash, mu_ratio=1):
    """Wash duration in units of time. C=0, equal Δp and frame-press geometry.

    Both volumes use the same units. mu_ratio = mu_wash / mu_filtrate.
    """
    if min(time, filtrate, mu_ratio) <= 0 or wash < 0:
        raise ValueError("Invalid duration, volumes or viscosity ratio")
    return 8 * time * wash / filtrate * mu_ratio


def wash_exposure(initial, final, thickness, flux):
    """Return K*t. Thickness in m, wash flux in m³/(m² s)."""
    if not 0 < final <= initial or min(thickness, flux) <= 0:
        raise ValueError("Invalid concentrations, thickness or flux")
    return thickness / flux * log(initial / final)


def filtrate_ratio(*, surface=1, pressure=1, cake=1, viscosity=1, period=1):
    """Drum filter output ratio, C=0, fixed immersed fraction and cake resistivity.

    Inputs are new/old ratios. cake means dry solids mass per volume of filtrate.
    """
    if min(surface, pressure, cake, viscosity, period) <= 0:
        raise ValueError("Ratios must be positive")
    return surface * sqrt(pressure / (cake * viscosity * period))
