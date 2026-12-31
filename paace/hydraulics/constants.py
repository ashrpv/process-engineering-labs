"""Constants module for applied hydraulics calculations."""

# Physical constants
GRAVITY = 9.81  # m/s^2
STANDARD_PRESSURE_PA = 101325  # Pa (1 atm)
STANDARD_TEMPERATURE_K = 273.15  # K (0°C)
MMHG_TO_PA = 133.322  # Conversion factor from mmHg to Pa

KGF_CM2_TO_PA = 1e4 * GRAVITY  # using the same rounded g as hydrostatic head
GAS_CONSTANT = 8314.462618  # J/(kmol K)

# Molecular masses, kg/kmol
MOLECULAR_MASSES = {
    "CO2": 44,
    "N2": 28,
    "H2O": 18,
    "H2": 2,
    "CO": 28,
    "C2H6": 30,
    "air": 28.96,
}
