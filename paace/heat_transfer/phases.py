"""Saturated-fluid properties and steam duty. Absolute pressure in Pa."""

from dataclasses import dataclass

from ..hydraulics.constants import STANDARD_TEMPERATURE_K as T0


@dataclass(frozen=True)
class Saturation:
    temperature: float  # °C
    latent: float  # J/kg
    liquid_entropy: float  # J/(kg K)
    vapor_entropy: float  # J/(kg K)


def saturation(pressure, fluid="Water"):
    """Read both ends of a saturation tie line from CoolProp."""
    from CoolProp.CoolProp import PropsSI

    if not PropsSI("ptriple", fluid) < pressure < PropsSI("pcrit", fluid):
        raise ValueError("Pressure must be between triple and critical pressures")
    liquid, vapor = PropsSI(["T", "H", "S"], "P", pressure, "Q", [0, 1], fluid)
    return Saturation(float(liquid[0]-T0), float(vapor[1]-liquid[1]),
                      float(liquid[2]), float(vapor[2]))


def steam_duty(sat, minimum, inlet=None, cp=2140, quality=1):
    """Useful J/kg at constant pressure down to the minimum steam temperature.

    Stop at saturated liquid or at the temperature floor, whichever comes
    first. No subcooling. Supply inlet °C only for dry superheated vapor.
    """
    if cp <= 0 or not 0 <= quality <= 1:
        raise ValueError("Invalid specific heat or quality")
    if inlet is None:
        inlet = sat.temperature
    elif quality != 1 or inlet < sat.temperature:
        raise ValueError("Superheated inlet must be dry and above saturation")
    latent = sat.latent * quality if sat.temperature >= minimum else 0
    return latent + cp * max(0, inlet - max(minimum, sat.temperature))


def boiling_factor(liquid, vapor):
    """Dimensionless factor b from phase densities (kg/m³)."""
    if not 0 < vapor < liquid:
        raise ValueError("Phase densities must satisfy 0 < vapor < liquid")
    return .075 + .75 * (vapor / (liquid - vapor))**(2/3)


def nucleate_boiling(b, k, nu, sigma, temperature, superheat):
    """Nucleate boiling. Input m²/s, N/m, saturation °C, superheat K."""
    if min(b, k, nu, sigma, T0 + temperature, superheat) <= 0:
        raise ValueError("Positive properties and wall superheat required")
    return b**3 * (k*superheat)**2 / (nu*sigma*(T0+temperature))


def vertical_condensation(flow, diameter, count, rho, mu, k, correction=1):
    """External condensation on vertical tubes, kg/s and OD in m."""
    if min(flow, diameter, count, rho, mu, k, correction) <= 0:
        raise ValueError("Positive flow, geometry, properties and correction required")
    return 3.78 * correction * k * (rho**2*diameter*count/(mu*flow))**(1/3)


def steam_bundle(diameter, delta, a_t, rows_factor, air_factor=1):
    """Horizontal tubes with supplied steam, row and air correction factors."""
    if min(diameter, delta, a_t) <= 0:
        raise ValueError("Positive diameter, temperature drop and A required")
    if not (0 < rows_factor <= 1 and 0 < air_factor <= 1):
        raise ValueError("Correction factors must lie in (0, 1]")
    return 1.28 * rows_factor * air_factor * a_t / (diameter*delta)**.25


def coolant_rate(sat, flow, cp, inlet, approach):
    """Coolant flow for isothermal condensation in the same mass/time units as flow.

    approach is the temperature difference between the saturated condensate
    and the coolant outlet. No subcooling, superheat or heat losses.
    """
    rise = sat.temperature - approach - inlet
    if rise <= 0 or cp <= 0 or approach < 0 or flow < 0:
        raise ValueError("Check usable temperature rise, flow and heat capacity")
    return flow * sat.latent / (cp * rise)
