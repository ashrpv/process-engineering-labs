"""Ideal isentropic compression, clearance and intercooling."""

from math import ceil, log


def temperature_ratio(pressure_ratio, k):
    """T_out / T_in for one ideal-gas stage, absolute temperatures."""
    if pressure_ratio < 1 or k <= 1:
        raise ValueError("Require compression ratio >= 1 and k > 1")
    return pressure_ratio**((k-1)/k)


def pressure_limit(t_in, t_max, k):
    """Maximum pressure ratio from an outlet temperature limit, both in K."""
    if not 0 < t_in < t_max or k <= 1:
        raise ValueError("Require 0 < inlet < limit and k > 1")
    return (t_max/t_in)**(k/(k-1))


def stage_count(pressure_ratio, max_ratio):
    """Least number of equal stages, with full intercooling."""
    if pressure_ratio <= 1 or max_ratio <= 1:
        raise ValueError("Pressure ratios must exceed 1")
    n = max(1, ceil(log(pressure_ratio)/log(max_ratio)))
    # Avoid an extra stage if logs rounded up at an exact power.
    if n > 1 and max_ratio**(n-1) >= pressure_ratio:
        n -= 1
    return n + int(max_ratio**n < pressure_ratio)


def specific_work(t_in, pressure_ratio, k, gas_constant, stages=1):
    """Theoretical work in J/kg, equal ratios and inlet T (K).

    gas_constant is specific, in J/(kg K). Full cooling between stages.
    """
    if not isinstance(stages, int) or stages < 1 or min(t_in, gas_constant) <= 0:
        raise ValueError("Require positive integer stages, temperature and R")
    if pressure_ratio < 1:
        raise ValueError("Require compression ratio >= 1")
    rise = temperature_ratio(pressure_ratio**(1/stages), k) - 1
    return stages * gas_constant * t_in * k/(k-1) * rise


def volumetric_efficiency(pressure_ratio, clearance, expansion_exponent):
    """Clearance re-expansion model. Delivery stops at zero."""
    if pressure_ratio < 1 or clearance < 0 or expansion_exponent <= 0:
        raise ValueError("Check pressure ratio, clearance and exponent")
    return max(0, 1 - clearance * (pressure_ratio**(1/expansion_exponent) - 1))


def ratio_for_efficiency(efficiency, clearance, expansion_exponent):
    """Inverse clearance model. Zero efficiency gives the onset of zero delivery."""
    if not 0 <= efficiency <= 1 or clearance <= 0 or expansion_exponent <= 0:
        raise ValueError("Check target efficiency, clearance and exponent")
    return (1 + (1-efficiency)/clearance)**expansion_exponent
