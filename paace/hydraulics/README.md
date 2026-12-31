# Applied hydraulics

The [flow and power lab](../../flow_and_power.ipynb) combines pipe losses with pump selection. The hydraulics package itself needs only the Python standard library.

| Module | Operations |
|---|---|
| [constants](constants.py) | Standard conditions, conversions and molar masses in kg/kmol |
| [hydraulics](hydraulics.py) | Ideal gas density, static pressure and hydraulic press |
| [gas_properties](gas_properties.py) | Gas volume conversion, composition and viscosity |
| [geometry](geometry.py) | Pipe bore from OD and wall thickness, circular area and hydraulic radii |
| [fluid_mechanics](fluid_mechanics.py) | Shell and annular flow areas, velocities, equivalent diameters, Reynolds numbers and flow regimes |
| [correlations](correlations.py) | Interpolation, reference viscosity method, coil transition, velocity profile and valve coefficients |
| [losses](losses.py) | Darcy factors and losses, pressure balance, power, flow meters, dry random rings and gravity flow |
| [network](network.py) | System head curve and operating point on a tabulated pump curve |

## Units and conventions

Use metres, seconds, kilograms, pascals, Pa·s and watts. The notebook handles conversions at the boundaries.

- `gas_density_pa` takes absolute pressure in Pa and `gas_density` in atm. Both take temperature in °C. `gas_viscosity_temp` takes kelvin.
- `gas_volume` preserves the input volume or flow unit. Its default reference pressure is **101325 Pa**. For pressures expressed in atmospheres pass `normal_pressure=1` explicitly.
- `bore` converts outside diameter and wall thickness from mm to an internal diameter in m. The flow argument to `velocity_tube_tube`, `velocity_hull_tube` and `reynolds_tube_tube` is in m³/h. Supply the outside diameter of the inner tube and inside diameter of the shell.
- Supply `points=` for coil and velocity profile correlations. For valves pass `sizes=` and, when needed, `correction=`. All curves need strictly increasing abscissae.
- `viscosity_by_reference` interpolates log viscosity by default. Use `log_scale=False` to check sensitivity to linear interpolation in viscosity.
- `darcy_factor` uses the dimensionless ratio e/d. Results in the transition region are estimates. The pressure balance includes the outlet velocity head once by default. Use `outlet=False` for equal endpoint velocities.
- `darcy_factor_from_loss` recovers the Darcy factor from a straight pipe's friction loss. Remove other pressure terms and divide out any coil or temperature multiplier before passing the pressure drop in Pa.
- `system_curve` returns the static head in m and a quadratic coefficient for m³/s. Divide the coefficient by 3600² for a pump curve in m³/h. `operating_point` never extrapolates outside the supplied data.
- `operating_points` also handles non-monotone characteristics. It returns every intersection with the quadratic system curve, including a tangency or two intersections within one measured segment. Use consistent units for both curves.

## Example

From the repository root, evaluate the friction loss of a straight pipe.

```python
from paace.hydraulics.fluid_mechanics import reynolds
from paace.hydraulics.losses import darcy_factor, friction_loss

rho, mu, speed, diameter = 998, 1.005e-3, 1.4, 0.05
re = reynolds(speed, diameter, rho, mu)
factor = darcy_factor(re, 0.0002 / diameter)
drop_pa = friction_loss(rho, speed, 10, diameter, factor)
```

For examples of gas density, pressure, volume conversion and shell geometry, run `python -m paace.hydraulics.demo` from the repository root.
