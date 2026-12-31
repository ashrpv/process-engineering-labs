# Process engineering modules

Import `paace` from the repository root. See the [interactive labs and setup](../README.md) for worked examples. Each module documents its input units. Check the time basis of rates and the composition basis before combining operations.

| Package | Main operations |
|---|---|
| [Hydraulics](hydraulics/) | Gas properties, geometry, pressure loss, flow metering, pump and network intersections |
| [Machinery](machinery/) | Pump and fan similarity, piston flow, compression and isobars |
| [Separation](separation/) | Settling, filtration, centrifugal separation, fluidization and impellers |
| [Adsorption](adsorption/) | Bed inventory, service time, pore filling, heat of uptake |
| [Heat transfer](heat_transfer/) | Properties, thermal resistances, convection, saturation and phase changes |
| [Evaporation](evaporation/) | Concentration, steam demand, boiling points and crystallization |
| [Drying](drying/) | Moist air, wet and dry bases, drying kinetics and heating coils |
| [Refrigeration](refrigeration/) | Vapour compression, throttling, liquefaction and expanders |
| [Mass transfer](mass_transfer/) | Concentration bases, diffusion, transfer units and absorber sizing |
| [Distillation](distillation/) | Phase equilibrium, differential distillation and column stepping |
| [Extraction](extraction/) | Equilibrium data, crossflow, countercurrent contacts and leaching |

## Working with measurements

Pass measured data directly. For example, a settling model can use a monotone curve of Archimedes and Lyashchenko numbers. Here the points come from a synthetic power law for testing the interpolation and its inverse.

```python
from math import isclose
from paace.separation.settling import Settling

model = Settling(solid=2200, fluid=990, mu=0.0013)
points = [(a, 0.1 * a**0.6) for a in (100, 1000, 10000)]
diameter = 0.00055
speed = model.terminal(diameter, ar_ly=points)
assert isclose(model.equivalent_diameter(speed, ar_ly=points), diameter)
```

Use [MIT](../LICENSES/MIT.txt) for project code and [CC BY 4.0](../LICENSES/CC-BY-4.0.txt) for original project explanations and plots. See the [licensing notes](../README.md#авторские-права-и-лицензии) for attribution and exclusions.
