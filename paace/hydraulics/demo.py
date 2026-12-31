"""Examples for paace.hydraulics. Run with python -m paace.hydraulics.demo."""

from math import isclose

from .constants import MOLECULAR_MASSES, STANDARD_PRESSURE_PA
from .fluid_mechanics import equi_diameter_hull_tube
from .gas_properties import gas_volume
from .hydraulics import gas_density_pa, pressure_static


def main():
    """Compare a gas stream at two states and calculate head and shell geometry."""
    normal_flow = 48  # m³/h at 0 °C and 1 atm
    pressure, temperature = 240000, 38  # Pa absolute, °C
    molar_mass = MOLECULAR_MASSES["CO2"]
    flow = gas_volume(normal_flow, pressure, temperature)
    density = gas_density_pa(molar_mass, temperature, pressure)
    mass_flow = normal_flow * gas_density_pa(molar_mass, 0, STANDARD_PRESSURE_PA)
    assert isclose(flow * density, mass_flow)
    print(f"CO₂ at {temperature} °C and {pressure/1000:g} kPa")
    print(f"Density {density:.3f} kg/m³, flow {flow:.2f} m³/h, mass flow {mass_flow:.2f} kg/h")

    head = pressure_static(rho=980, h=3.2)
    print(f"Hydrostatic pressure difference {head/1000:.2f} kPa")

    diameter = equi_diameter_hull_tube(12, .016, .14)
    print(f"Shell-side hydraulic diameter {diameter*1000:.1f} mm")


if __name__ == "__main__":
    main()
