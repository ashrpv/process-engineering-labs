"""Nonvolatile solutes and water. Mass fractions, kg or kg/h, °C, J/kg, W."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Balance:
    """Feed, concentrate and evaporated water, all on the same mass basis."""

    feed: float
    product: float
    vapor: float


def concentrate(x_in, x_out, *, feed=None, product=None, vapor=None):
    """Solve given exactly one known mass or flow and two fractions."""
    if not 0 < x_in < x_out <= 1:
        raise ValueError("Expected 0 < inlet fraction < outlet fraction <= 1")
    known = [v for v in (feed, product, vapor) if v is not None]
    if len(known) != 1 or known[0] <= 0:
        raise ValueError("Supply one positive feed, product or vapor quantity")
    if feed is None:
        feed = product*x_out/x_in if product is not None else vapor*x_out/(x_out-x_in)
    product = feed*x_in/x_out
    return Balance(feed, product, feed-product)


def outlet_fraction(feed, fraction, vapor):
    """Mass fraction in concentrate after removal of pure solvent."""
    if feed <= 0 or not 0 < fraction <= 1 or not 0 <= vapor <= feed*(1-fraction):
        raise ValueError("Check feed and available water")
    return feed*fraction/(feed-vapor)


def effect_profile(feed, x_in, x_out, weights):
    """Return pairs of vapor rate and outlet fraction in consecutive effects."""
    weights = list(weights)
    if not weights or min(weights) <= 0:
        raise ValueError("Positive evaporation weights required")
    base = concentrate(x_in, x_out, feed=feed).vapor/sum(weights)
    remaining = feed
    rows = []
    for weight in weights:
        removed = weight*base
        remaining -= removed
        rows.append((removed, feed*x_in/remaining))
    return rows


def mixture_cp(components):
    """Mass-weighted heat capacity for (mass, cp) pairs."""
    components = list(components)
    if any(m < 0 or cp <= 0 for m, cp in components):
        raise ValueError("Invalid component data")
    total = sum(m for m, _ in components)
    if total <= 0:
        raise ValueError("Empty mixture")
    return sum(m*cp for m, cp in components)/total


def solution_cp(fraction, solute_cp=None, water_cp=4190):
    """Dilute approximation or mixture with explicit solute cp in J/(kg K)."""
    if not 0 <= fraction <= 1 or water_cp <= 0:
        raise ValueError("Invalid fraction or heat capacity")
    if solute_cp is None:
        if fraction > .2:
            raise ValueError("Supply solute cp above 20 mass percent")
        return water_cp*(1-fraction)
    return mixture_cp([(1-fraction, water_cp), (fraction, solute_cp)])


def evaporation_heat(vapor_h, outlet, water_cp=4190):
    """Effective J/kg of evaporated water, 0 °C enthalpy reference."""
    heat = vapor_h - water_cp*outlet
    if heat <= 0 or water_cp <= 0:
        raise ValueError("Check vapor enthalpy and solution temperature")
    return heat


def duty(feed, vapor, cp, inlet, outlet, heat, loss_fraction=0):
    """Heating power in W. Rates in kg/h, heat from evaporation_heat.

    Feed cooling contributes negative sensible heat. Losses are specified
    relative to useful heat. A known absolute loss should be added separately.
    """
    if not 0 <= vapor <= feed or min(cp, heat) <= 0 or loss_fraction < 0:
        raise ValueError("Invalid rates, thermal properties or loss fraction")
    return (feed*cp*(outlet-inlet) + vapor*heat)*(1+loss_fraction)/3600


def steam_rate(power, latent, moisture=0):
    """kg/h of wet steam required, no condensate subcooling."""
    if not 0 <= moisture < 1 or latent <= 0 or power < 0:
        raise ValueError("Invalid steam state or power")
    return 3600*power/(latent*(1-moisture))


def condenser_ratio(latent, saturation_t, inlet, outlet, condensate_t=None, cp=4190):
    """Cooling water per kg of steam. By default a contact condenser.

    For a surface condenser, supply a separate condensate outlet temperature.
    Assumes constant and equal heat capacities for condensate and coolant.
    """
    if condensate_t is None:
        condensate_t = outlet
    if not (inlet < outlet < saturation_t and inlet <= condensate_t <= saturation_t):
        raise ValueError("Infeasible condenser temperatures")
    if min(latent, cp) <= 0:
        raise ValueError("Positive thermal properties required")
    return (latent + cp*(saturation_t-condensate_t))/(cp*(outlet-inlet))


def contact_outlet(water, vapor, inlet, saturation_t, latent, cp=4190):
    """Mixture temperature in a direct-contact condenser, no heat losses."""
    if min(water, vapor, latent, cp) <= 0:
        raise ValueError("Positive rates and thermal properties required")
    t = (water*inlet + vapor*(saturation_t + latent/cp))/(water+vapor)
    if t >= saturation_t:
        raise ValueError("Insufficient water for complete condensation")
    return t


def vapor_rate(power, feed, cp, inlet, outlet, heat):
    """Invert duty for the vapor rate in kg/h, given net heating power in W."""
    if power < 0 or feed <= 0 or min(cp, heat) <= 0:
        raise ValueError("Check power, feed and thermal properties")
    vapor = (3600*power + feed*cp*(inlet-outlet))/heat
    if not 0 <= vapor <= feed:
        raise ValueError("Infeasible vapor rate")
    return vapor
