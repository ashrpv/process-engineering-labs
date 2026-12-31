"""Numerical and physical checks for pumps and compressors."""

import math
import unittest
from importlib.util import find_spec

from ..hydraulics.correlations import interpolate
from ..hydraulics.network import operating_points, system_curve
from .compression import (
    pressure_limit, ratio_for_efficiency, specific_work, stage_count,
    temperature_ratio, volumetric_efficiency,
)
from .diagrams import State, at_entropy, gas_isobar
from .pumps import (
    affinity, cavitation_margin, installed_power_range, piston_flow, speed_for_duty,
)


class TestMachinery(unittest.TestCase):
    def test_piston_displacement(self):
        # Two revolutions per second. A half-bore rod displaces a quarter of the area.
        args = (.12, .16, 120)
        q = piston_flow(*args)
        self.assertAlmostEqual(q, math.pi*.06**2 * .16 * 2)
        self.assertAlmostEqual(piston_flow(*args, rod=0), 2*q)
        self.assertAlmostEqual(piston_flow(*args, .93, rod=.06), .93 * 1.75 * q)
        with self.assertRaises(ValueError):
            piston_flow(*args, rod=.12)

    def test_power_and_suction(self):
        self.assertEqual(installed_power_range(800, factors=(1.25, 1.75)), (1000, 1400))
        self.assertAlmostEqual(cavitation_margin(.03, 800), cavitation_margin(.12, 400))
        for power, factors in [(0, (1, 2)), (80, (2, 1)), (10, (.5, 1))]:
            with self.assertRaises(ValueError):
                installed_power_range(power, factors=factors)

    def test_characteristic_roots(self):
        # A rising segment can intersect a parabola twice or just touch it.
        self.assertEqual(operating_points([(0, 1), (4, 17)], 4, 1), [(1, 5), (3, 13)])
        self.assertEqual(operating_points([(0, 1), (4, 17)], 5, 1), [(2, 9)])
        self.assertEqual(operating_points([(0, 1), (4, 17)], 6, 1), [])
        # At a knot, return the same point only once.
        self.assertEqual(operating_points([(0, 3), (2, 4), (5, 2)], 0, 1), [(2, 4)])
        with self.assertRaises(ValueError):
            operating_points([(1, 3), (1, 4)], 0, 1)

    def test_pump_and_network(self):
        curve = [(q, 25 - q/20) for q in range(0, 501, 100)]
        for lift in (3, 10):
            h, k = system_curve(.06, 110, .025, 1000, lift, 0)
            (point,) = operating_points(curve, h, k/60000**2)
            q, head = point
            self.assertAlmostEqual(head, interpolate(q, curve))
            self.assertAlmostEqual(head, lift+k*(q/60000)**2)

    def test_fan_speed_check(self):
        curve = [(q, 600 - q/4) for q in range(250, 2001, 250)]
        q, dp, _ = affinity(800, 400, 1, 1.2)
        speed = speed_for_duty(curve, 1000, q, dp)
        self.assertAlmostEqual(speed, 1200)
        self.assertEqual(affinity(1, 2, 3, 2), (2, 8, 24))
        with self.assertRaises(ValueError):
            speed_for_duty(curve, 1000, 1, 10000)


class TestCompression(unittest.TestCase):
    def test_temperature_and_work(self):
        # For k = 1.4 a pressure ratio of 1.25**3.5 gives T2/T1 = 1.25.
        t1, k, gas_r = 288, 1.4, 287
        ratio = 1.25**3.5
        work = specific_work(t1, ratio, k, gas_r)
        self.assertAlmostEqual(work, 3.5 * gas_r * 72)
        self.assertAlmostEqual(work, gas_r * 3.5 * t1 * (temperature_ratio(ratio, k) - 1))
        self.assertEqual(specific_work(300, 1, k, gas_r), 0)
        with self.assertRaises(ValueError):
            specific_work(t1, 9, k, gas_r, 0)

    def test_intercooling(self):
        work = specific_work(293.15, 9, 1.4, 287, 2)
        self.assertAlmostEqual(work, 2*specific_work(293.15, 3, 1.4, 287))
        self.assertLess(work, specific_work(293.15, 9, 1.4, 287))
        self.assertGreater(work, 287*293.15*math.log(9))

    def test_stages_at_temperature_limit(self):
        limit = pressure_limit(305, 390, 1.35)
        self.assertAlmostEqual(305 * temperature_ratio(limit, 1.35), 390)
        self.assertEqual(stage_count(40, limit), 4)
        self.assertEqual(stage_count(limit**3, limit), 3)
        self.assertEqual(stage_count(limit**3 * 1.0001, limit), 4)
        self.assertEqual(stage_count(27, 3), 3)
        self.assertEqual(stage_count(27.001, 3), 4)

    def test_clearance(self):
        # The trapped gas triples its volume at this pressure ratio.
        self.assertAlmostEqual(volumetric_efficiency(3**1.3, .045, 1.3), .91)
        for target in (0, 0.2, 1):
            ratio = ratio_for_efficiency(target, 0.07, 1.2)
            self.assertAlmostEqual(volumetric_efficiency(ratio, 0.07, 1.2), target)
        self.assertEqual(volumetric_efficiency(1000, 0.07, 1.2), 0)
        self.assertEqual(volumetric_efficiency(2, 0, 1.2), 1)

    def test_isobar_interpolation(self):
        row = [State(280, 100, 1000, 3), State(320, 200, 1200, 2)]
        self.assertEqual(at_entropy(row, 125), State(290, 125, 1050, 2.75))
        with self.assertRaises(ValueError):
            at_entropy(row, 210)

    @unittest.skipUnless(find_spec("CoolProp"), "Requires CoolProp for T–s diagrams")
    def test_isobar_against_direct_flash(self):
        from CoolProp.CoolProp import PropsSI

        p1, p2 = 1.3e6, 3.6e6
        start = gas_isobar("CO2", p1, 286, 400)[0]
        end = at_entropy(gas_isobar("CO2", p2, 295, 430), start.entropy)
        direct = PropsSI("H", "P", p2, "S", start.entropy, "CO2")
        self.assertAlmostEqual(end.enthalpy, direct, delta=1)  # J/kg
        self.assertGreater(end.enthalpy, start.enthalpy)
        with self.assertRaises(ValueError):
            gas_isobar("CO2", p2, 245, 430)


if __name__ == "__main__":
    unittest.main()
