"""Hydraulic balances, flow regimes and unit conversions."""

import math
import unittest

from .constants import GRAVITY, MOLECULAR_MASSES, STANDARD_PRESSURE_PA
from .correlations import (
    critical_re_coil, interpolate, mean_to_centerline, straight_valve_zeta,
    viscosity_by_reference,
)
from .fluid_mechanics import (
    equi_diameter_hull_tube, flow_regime, reynolds, reynolds_tube_tube, shell_area,
)
from .gas_properties import gas_mixture_viscosity, gas_volume, mole_fractions
from .geometry import area, bore, hydr_r_ring
from .hydraulics import gas_density, gas_density_pa, pressure_static
from .losses import (
    coil_factor, darcy_factor, darcy_factor_from_loss, dry_ring_loss, friction_loss, gravity_velocity,
    input_power, meter_flow, pipe_diameter, pipe_pressure, poiseuille_flow,
)
from .network import operating_point, system_curve


class TestHydraulics(unittest.TestCase):
    def test_gas_mass_and_static_pressure(self):
        mass = MOLECULAR_MASSES["CO2"]
        self.assertEqual(mass, 44)
        self.assertAlmostEqual(gas_density(mass, 0, 1), 1.963, places=3)
        self.assertAlmostEqual(pressure_static(960, 2.5), 2400 * GRAVITY)

    def test_density_and_flow_use_absolute_pressure(self):
        atm = STANDARD_PRESSURE_PA
        self.assertAlmostEqual(gas_density(44, 85, 2), gas_density_pa(44, 85, 2*atm))
        self.assertAlmostEqual(gas_volume(100, 2*atm, 0), 50)
        self.assertAlmostEqual(gas_volume(100, 2, 0, normal_pressure=1), 50)
        q = gas_volume(72, 250000, 46)
        self.assertAlmostEqual(q * gas_density_pa(28, 46, 250000), 72 * gas_density(28, 0, 1))
        with self.assertRaises(ValueError):
            gas_density_pa(28, 10, 0)

    def test_mixture(self):
        y = mole_fractions({"H2": 1, "N2": 14}, {"H2": 2, "N2": 28})
        self.assertEqual(y, {"H2": 0.5, "N2": 0.5})
        # Equal mass contributions give the harmonic mean.
        mu = gas_mixture_viscosity([2, 6], [0.5, 0.5], [1, 1])
        self.assertAlmostEqual(mu, 3)
        with self.assertRaises(ValueError):
            gas_mixture_viscosity([2], [], [1])

    def test_reference_viscosity(self):
        data = [(0, 16), (10, 8), (20, 4), (30, 2)]
        theta, mu = viscosity_by_reference(50, (20, 16), (40, 8), data)
        self.assertAlmostEqual(theta, 15)
        self.assertAlmostEqual(mu, math.sqrt(8 * 4))
        with self.assertRaises(ValueError):
            viscosity_by_reference(100, (20, 16), (40, 8), data)

    def test_linear_viscosity_scale(self):
        reference = [(0, 40), (10, 20), (20, 10)]
        # Equivalent temperatures 5 and 10 give 15 at the target.
        pair = viscosity_by_reference(60, (20, 30), (40, 20), reference, log_scale=False)
        self.assertEqual(pair, (15, 15))
        with self.assertRaises(ValueError):
            viscosity_by_reference(60, (20, 30), (40, 0), reference, log_scale=False)

    def test_annulus(self):
        inner, outer = 0.04, bore(74, 2)
        self.assertAlmostEqual(outer, 0.07)
        self.assertAlmostEqual(4 * hydr_r_ring(inner/2, outer/2), outer - inner)
        self.assertAlmostEqual(equi_diameter_hull_tube(1, inner, outer), outer - inner)
        flow = 3600 * (area(outer) - area(inner)) * .2
        re = reynolds_tube_tube(flow, inner, outer, .001, 1000)
        self.assertAlmostEqual(re, 6000)
        self.assertEqual(flow_regime(re), "Переходное течение")
        with self.assertRaises(ValueError):
            shell_area(2, 1, 1)

    def test_shell_hydraulic_diameter(self):
        # Four 20 mm tubes inside a 120 mm shell. Use the full wetted perimeter.
        diameter = equi_diameter_hull_tube(4, .02, .12)
        self.assertAlmostEqual(diameter, (.12**2 - 4*.02**2) / (.12 + 4*.02))

    def test_correlations(self):
        sizes = [(30, 2), (70, 1)]
        scale = [(100, 2), (500, 1)]
        self.assertAlmostEqual(straight_valve_zeta(50, 300, sizes=sizes, correction=scale), 2.25)
        self.assertEqual(straight_valve_zeta(70, 900, sizes=sizes), 1)
        self.assertAlmostEqual(mean_to_centerline(1e5, points=[(1e4, .7), (1e6, .9)]), .8)
        self.assertAlmostEqual(critical_re_coil(2, 100, points=[(.01, 3000), (.03, 5000)]), 4000)
        self.assertAlmostEqual(coil_factor(0.038, 1), 1.13452)
        with self.assertRaises(ValueError):
            straight_valve_zeta(50, 900, sizes=sizes, correction=scale)
        with self.assertRaises(ValueError):
            mean_to_centerline(1e3, points=[(1e4, .7), (1e6, .9)])
        with self.assertRaises(ValueError):
            interpolate(11, [(0, 1), (10, 3)])

    def test_friction_branches(self):
        self.assertAlmostEqual(darcy_factor(1000), 0.064)
        self.assertAlmostEqual(darcy_factor(10000), 0.0316)
        self.assertAlmostEqual(darcy_factor(1e5, 0.002), 0.025, delta=0.0003)
        self.assertGreater(darcy_factor(1e5, 0.003), darcy_factor(1e5, 0.002))
        with self.assertRaises(ValueError):
            darcy_factor(0)

    def test_friction_factor_from_loss(self):
        # L/d = 100 and velocity pressure = 2000 Pa.
        self.assertAlmostEqual(darcy_factor_from_loss(6000, 1000, 2, 10, 0.1), 0.03)
        for drop, speed in [(-1, 2), (6000, 0)]:
            with self.assertRaises(ValueError):
                darcy_factor_from_loss(drop, 1000, speed, 10, 0.1)

    def test_poiseuille_matches_darcy(self):
        rho, mu, length, d = 1080, .036, 36, .016
        dp = pressure_static(rho, 4.5)
        flow = poiseuille_flow(dp, length, d, mu)
        self.assertGreater(flow, 0)
        self.assertAlmostEqual(poiseuille_flow(dp, length, 2*d, mu) / flow, 16)
        w = flow / area(d)
        re = reynolds(w, d, rho, mu)
        self.assertLess(re, 2300)
        self.assertAlmostEqual(friction_loss(rho, w, length, d, darcy_factor(re)), dp)

    def test_diameter_round_trip(self):
        speed, bore, length, factor = 1.6, .064, 48, .022
        q = area(bore) * speed
        head = factor * (length/bore) * speed**2 / (2*GRAVITY)
        d = pipe_diameter(q, length, head, factor)
        self.assertAlmostEqual(d, bore)
        dp = friction_loss(990, q / area(d), length, d, factor)
        self.assertAlmostEqual(dp, 990 * GRAVITY * head)

    def test_meter_and_velocity_of_approach(self):
        # The pressure difference corresponds to an ideal speed of 4 m/s.
        args = (8000, 1000, .032, .96)
        q = meter_flow(*args)
        self.assertAlmostEqual(q/area(.032), .96*4)
        venturi = meter_flow(*args, upstream=.096)
        self.assertAlmostEqual(venturi / q, math.sqrt(81 / 80))
        with self.assertRaises(ValueError):
            meter_flow(*args, upstream=.032)

    def test_gravity_and_power(self):
        head, length, diameter, zeta, factor = 3.6, 24, .048, 3.8, .021
        w = gravity_velocity(head, length, diameter, zeta, factor)
        dp = pipe_pressure(980, w, length, diameter, factor, zeta=zeta)
        self.assertAlmostEqual(dp, pressure_static(980, head))
        self.assertAlmostEqual(input_power(0.01, 100000, 0.5), 2000)
        with self.assertRaises(ValueError):
            input_power(0.01, 100000, 0)

    def test_system_and_pump_intersection(self):
        h0, k = system_curve(.08, 250, .024, 990, 6, 30000)
        pump = [(q, 32 - .5*q) for q in range(0, 61, 10)]
        q, h = operating_point(pump, h0, k/3600**2)
        self.assertAlmostEqual(h, 32 - q/2)
        dp = pipe_pressure(990, q/3600/area(.08), 250, .08, .024,
                           lift=6, back_pressure=30000)
        self.assertAlmostEqual(dp, 990*GRAVITY*h)

    def test_pump_limits(self):
        pump = [(0, 6), (1, 5), (2, 4)]
        self.assertEqual(operating_point(pump, 4, 1), (1, 5))
        self.assertEqual(operating_point(pump, 6, 1), (0, 6))
        with self.assertRaises(ValueError):
            operating_point(pump, 10, 1)
        with self.assertRaises(ValueError):
            operating_point([(1, 2), (1, 1)], 0, 1)

    def test_dry_rings(self):
        packing = (.76, 215, 1.15, 1.9e-5)
        re, dp = dry_ring_loss(1.8, .55, *packing)
        self.assertGreater(re, 40)
        self.assertAlmostEqual(dry_ring_loss(3.6, .55, *packing)[1], 2*dp)
        # Below Re = 40 the pressure drop is proportional to velocity.
        low_re, low = dry_ring_loss(1.8, .012, *packing)
        re2, double = dry_ring_loss(1.8, .024, *packing)
        self.assertLess(low_re, re2)
        self.assertLess(re2, 40)
        self.assertAlmostEqual(double, 2*low)


if __name__ == "__main__":
    unittest.main()
