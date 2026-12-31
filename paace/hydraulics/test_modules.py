"""Numerical checks of the hydraulic models, independent of notebook outputs."""

import math
import unittest

from .constants import GRAVITY, STANDARD_PRESSURE_PA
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
    def test_density_and_flow_use_absolute_pressure(self):
        atm = STANDARD_PRESSURE_PA
        self.assertAlmostEqual(gas_density(44, 0, 1), 1.963, places=3)
        self.assertAlmostEqual(gas_density(44, 85, 2), gas_density_pa(44, 85, 2*atm))
        self.assertAlmostEqual(gas_volume(100, 2*atm, 0), 50)
        self.assertAlmostEqual(gas_volume(100, 2, 0, normal_pressure=1), 50)
        q = gas_volume(6400, 395625, 120)
        self.assertAlmostEqual(q * gas_density_pa(28, 120, 395625), 6400 * gas_density(28, 0, 1))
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
        rho, mu, length, d = 1230, 0.097, 110, 0.025
        dp = pressure_static(rho, 10)
        flow = poiseuille_flow(dp, length, d, mu)
        self.assertAlmostEqual(flow * 60000, 6.51, delta=0.01)
        w = flow / area(d)
        re = reynolds(w, d, rho, mu)
        self.assertLess(re, 2300)
        self.assertAlmostEqual(friction_loss(rho, w, length, d, darcy_factor(re)), dp)

    def test_diameter_round_trip(self):
        q = 10 / 3600
        d = pipe_diameter(q, 150, 10, 0.03)
        self.assertAlmostEqual(d, 0.04915, places=5)
        dp = friction_loss(1000, q / area(d), 150, d, 0.03)
        self.assertAlmostEqual(dp, 1000 * GRAVITY * 10)

    def test_meter_and_velocity_of_approach(self):
        q = meter_flow(12708, 900, 0.076, 0.61)
        self.assertAlmostEqual(q * 900 * 3600, 47646, delta=5)
        venturi = meter_flow(12708, 900, 0.076, 0.61, upstream=0.152)
        self.assertAlmostEqual(venturi / q, math.sqrt(16 / 15))

    def test_gravity_and_power(self):
        w = gravity_velocity(7.2, 49, 0.0279, 6.5, 0.025)
        dp = pipe_pressure(926, w, 49, 0.0279, 0.025, zeta=6.5)
        self.assertAlmostEqual(dp, pressure_static(926, 7.2))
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
        re, dp = dry_ring_loss(3, 0.4, 0.70, 330, 1.204, 18.3e-6)
        self.assertGreater(re, 40)
        self.assertAlmostEqual(dry_ring_loss(6, .4, .70, 330, 1.204, 18.3e-6)[1], 2*dp)
        # Below Re = 40 the pressure drop is proportional to velocity.
        low_re, low = dry_ring_loss(3, 0.01, 0.70, 330, 1.204, 18.3e-6)
        re2, double = dry_ring_loss(3, 0.02, 0.70, 330, 1.204, 18.3e-6)
        self.assertLess(low_re, re2)
        self.assertLess(re2, 40)
        self.assertAlmostEqual(double, 2*low)


if __name__ == "__main__":
    unittest.main()
