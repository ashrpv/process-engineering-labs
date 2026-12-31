"""Diffusion, resistances and film mass transfer in packed beds. SI except as noted."""

from dataclasses import dataclass
from math import sqrt

from ..hydraulics.constants import (
    GRAVITY, KGF_CM2_TO_PA, STANDARD_PRESSURE_PA, STANDARD_TEMPERATURE_K as T0,
)


def gas_diffusivity(t, pressure, molar_a, molar_b, volume_a, volume_b):
    """Gas pair diffusion. °C, Pa, kg/kmol, tabulated cm³/mol → m²/s."""
    if t <= -T0 or min(pressure, molar_a, molar_b, volume_a, volume_b) <= 0:
        raise ValueError("Invalid gas state or molecular properties")
    size = volume_a**(1/3)+volume_b**(1/3)
    return (4.3e-7*(t+T0)**1.5 * sqrt(1/molar_a+1/molar_b)
            / ((pressure/KGF_CM2_TO_PA)*size**2))


def scale_diffusivity(d_ref, t, pressure, ref_t=0, ref_pressure=STANDARD_PRESSURE_PA):
    """Temperature correction. °C and absolute pressures in matching units."""
    if min(t, ref_t) <= -T0 or min(d_ref, pressure, ref_pressure) <= 0:
        raise ValueError("Invalid reference or target state")
    return d_ref*(ref_pressure/pressure)*((t+T0)/(ref_t+T0))**1.5


def overall_gas(beta_g, beta_l, slope):
    """Gas-side overall coefficient, slope is d(gas equilibrium)/d(liquid).

    Use a common flux basis and the respective concentration units for each film.
    """
    if min(beta_g, beta_l, slope) <= 0:
        raise ValueError("Positive coefficients and equilibrium slope required")
    return 1/(1/beta_g+slope/beta_l)


@dataclass(frozen=True)
class Film:
    """Sherwood (Nu′) based on the stated characteristic length, m."""
    re: float
    sc: float
    sh: float
    length: float
    beta: float  # m/s


def gas_film(mass_flux, area, density, mu, diffusivity, diameter):
    """Gas film. Flux per total section, dry specific area, hydraulic ID."""
    if min(mass_flux, area, density, mu, diffusivity, diameter) <= 0:
        raise ValueError("Invalid gas or packing data")
    re = 4*mass_flux/(area*mu)
    if not 10 <= re <= 10000:
        raise ValueError("Gas film model requires 10 <= Re <= 10000")
    sc = mu/(density*diffusivity)
    sh = .407*re**.655*sc**.33
    return Film(re, sc, sh, diameter, sh*diffusivity/diameter)


def liquid_film(mass_flux, area, wetting, density, mu, diffusivity):
    """Liquid film, flux in kg/(m² s), dry specific area in m²/m³."""
    if not 0 < wetting <= 1 or min(mass_flux, area, density, mu, diffusivity) <= 0:
        raise ValueError("Invalid liquid or packing data")
    re = 4*mass_flux/(area*wetting*mu)
    sc = mu/(density*diffusivity)
    thickness = ((mu/density)**2/GRAVITY)**(1/3)
    sh = .0021*re**.75*sqrt(sc)
    return Film(re, sc, sh, thickness, sh*diffusivity/thickness)


def liquid_htu(film):
    """Dilute-liquid individual HTU in m on the same dilute mass basis."""
    return film.length*film.re**.25*sqrt(film.sc)/(4*.0021)
