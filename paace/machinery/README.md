# Pumps, fans and compressors

The [flow and power lab](../../flow_and_power.ipynb) shows how to combine a sample pump curve with a system model. Supply your own drive service factors to `installed_power_range(power, factors=(low, high))`.

| Module | Operations |
|---|---|
| [pumps.py](pumps.py) | Piston displacement, motor power ranges, cavitation allowance, affinity laws and required speed |
| [compression.py](compression.py) | Ideal isentropic work, stage count, thermal limit, clearance and volumetric efficiency |
| [diagrams.py](diagrams.py) | Single-phase gas isobars from CoolProp and interpolation in entropy |
| [plots.py](plots.py) | Measured performance curves, quadratic system curves and T–s diagrams using Matplotlib |
| [../hydraulics/network.py](../hydraulics/network.py) | All intersections of a measured characteristic with a quadratic curve |

Use absolute pressure in Pa, absolute temperature in K, specific gas constant in J/(kg K), speed in rpm and power in W. Piston flow is returned in m³/s at the inlet. Measured characteristics can keep their original units if the system curve and target use the same units. The affinity laws apply to corresponding points with unchanged impeller geometry and fluid density.

Compression work assumes identical ratios and full intercooling between stages. The gas diagram functions expect a single phase. Only the isobar generator requires CoolProp. Compare enthalpy differences within the same property model.

From the repository root, run the tests with Python's unittest module.

```bash
python -m unittest -v paace.machinery.test_machinery
```

The check against a direct pressure–entropy calculation is skipped if CoolProp is unavailable.
