"""Thermal resistances and exchanger driving forces. Temperatures in °C or K."""

from math import hypot, log1p, pi, sqrt


def plane_resistance(layers):
    """Sum thickness / conductivity for (m, W/(m K)) pairs. Result in m² K/W."""
    resistance = 0
    for thickness, conductivity in layers:
        if thickness < 0 or conductivity <= 0:
            raise ValueError("Invalid layer thickness or conductivity")
        resistance += thickness / conductivity
    return resistance


def cylinder_resistance(diameter, layers):
    """Return resistance per unit length (m K/W) and outer diameter (m).

    Start at the inner boundary of the first layer. Supply layers from
    inside out as (radial thickness in m, conductivity in W/(m K)).
    """
    if diameter <= 0:
        raise ValueError("Diameter must be positive")
    resistance = 0
    for thickness, conductivity in layers:
        if thickness < 0 or conductivity <= 0:
            raise ValueError("Invalid layer thickness or conductivity")
        resistance += log1p(2 * thickness / diameter) / (2 * pi * conductivity)
        diameter += 2 * thickness
    return resistance, diameter


def overall(alpha1, alpha2, resistance=0):
    """Overall coefficient in W/(m² K) on a common area basis."""
    if min(alpha1, alpha2) <= 0 or resistance < 0:
        raise ValueError("Invalid film coefficients or wall resistance")
    return 1 / (1 / alpha1 + resistance + 1 / alpha2)


def lmtd(a, b):
    """Log mean of terminal differences, with equal and zero limits."""
    if min(a, b) < 0:
        raise ValueError("Temperature cross at one end")
    if min(a, b) == 0:
        return 0.0
    if a == b:
        return a
    low, high = sorted((a, b))
    return (high - low) / log1p((high - low) / low)


def one_shell_pass(hot_in, hot_out, cold_in, cold_out):
    """Mean ΔT for one shell pass and an even number of tube passes."""
    a = hypot(hot_in - hot_out, cold_out - cold_in)
    total = hot_in - cold_out + hot_out - cold_in
    if hot_in < hot_out or cold_out < cold_in or total <= a:
        raise ValueError("Infeasible temperatures for this flow arrangement")
    return lmtd((total+a)/2, (total-a)/2)


def surface_flux(delta):
    """Combined indoor convective and radiative heat flux, W/m².

    Positive surface-to-room temperature difference. Surface ≤ 150 °C.
    """
    if delta < 0:
        raise ValueError("Expected surface at least as warm as ambient")
    return (9.74 + 0.07 * delta) * delta


def room_loss(hot, room, resistance):
    """Return surface °C and W/m² for a wall losing heat to still indoor air.

    All resistances between the hot side and exposed surface must refer
    to one m² of the exposed surface. Do not include the outside film.
    """
    if hot < room or resistance < 0:
        raise ValueError("Invalid temperatures or resistance")
    # ΔT_total = ΔT_out + R*(9.74 + 0.07*ΔT_out)*ΔT_out.
    b = 1 + 9.74 * resistance
    delta = 2*(hot-room) / (b + sqrt(b**2 + 0.28*resistance*(hot-room)))
    if room + delta > 150:
        raise ValueError("Surface outside the heat flux correlation range")
    return room + delta, surface_flux(delta)


def required_area(power, coefficient, delta):
    """Heat exchanger area (m²) for W, W/(m² K) and effective ΔT in K."""
    if min(coefficient, delta) <= 0 or power < 0:
        raise ValueError("Invalid heat duty or temperature difference")
    return power / (coefficient * delta)


def tube_conductance(inner, outer, conductivity, inside, outside):
    """Cylindrical conductance per metre, W/(m K).

    inside and outside include all local film and fouling resistances
    (m² K/W) on their own areas. Diameters in m.
    """
    if not 0 < inner <= outer or min(inside, outside) < 0:
        raise ValueError("Check geometry and surface resistances")
    wall, _ = cylinder_resistance(inner, [((outer-inner)/2, conductivity)])
    total = wall + inside/(pi*inner) + outside/(pi*outer)
    if total == 0:
        raise ValueError("Zero total thermal resistance")
    return 1 / total


def pipe_loss(hot, room, diameter, layers):
    """Surface °C and heat lost per metre (W/m) by a pipe in still air.

    hot is the temperature at the *outside* of the bare pipe. Supply its
    OD and any insulation layers as for cylinder_resistance.
    """
    wall, outer = cylinder_resistance(diameter, layers)
    # Convert the resistance per metre to the exposed surface basis.
    skin, q = room_loss(hot, room, wall * pi * outer)
    return skin, q * pi * outer
