"""Independent balances, empirical examples and inverse calculations for mechanical separation."""

import math
import unittest

from ..hydraulics.constants import GRAVITY as g
from ..hydraulics.geometry import area
from .centrifuges import (
    clarifier_capacity, decanter_capacity, decanter_cut, factor, friction_power,
    ring_speed_limit, spin_energy, wall_pressure,
)
from .charts import log_read
from .filtration import (
    dry_mass, filtrate_ratio, press_wash_time, suspension_density, wash_exposure,
)
from .fluidization import (
    bed_height, bed_loss, chart_voidage, critical_diameter, minimum_speed, voidage,
)
from .mixing import PowerLaw, chart_diameter, mixing_re, shaft_power
from .settling import Settling, air_properties, cyclone_size, thickener_area


class TestSettling(unittest.TestCase):
    def test_stokes_in_water_and_air(self):
        quartz = Settling(2600, 1000, 1.14e-3)
        self.assertAlmostEqual(quartz.stokes(1e-5), 7.65e-5, delta=1e-8)
        self.assertAlmostEqual(quartz.stokes_diameter(7.64912281e-5), 1e-5, places=12)
        self.assertAlmostEqual(quartz.stokes(1e-5, 2*g), 2*quartz.stokes(1e-5))
        self.assertAlmostEqual(air_properties(0)[0], 1.293)
        self.assertLess(air_properties(15)[1], air_properties(500)[1])

    def test_chart_axes_and_inverse(self):
        self.assertAlmostEqual(log_read(10, [(1, 1), (100, 1e4)]), 100)
        particle = Settling(2070, 970, .002)
        curve = [(x, x**.5) for x in (100, 10000)]
        d = (1000 / particle.archimedes(1))**(1/3)
        w = particle.terminal(d, ar_ly=curve)
        self.assertAlmostEqual(particle.ly(w), math.sqrt(1000))
        self.assertAlmostEqual(particle.equivalent_diameter(w, ar_ly=curve), d)
        self.assertAlmostEqual(particle.terminal(d), particle.suspension_speed(d))
        with self.assertRaises(ValueError):
            particle.terminal(1e-6, ar_ly=curve)

    def test_round_trip_at_chart_limits(self):
        particle = Settling(2500, 1000, 1e-3)
        points = [(a, .003*a) for a in (100, 300, 900)]
        for ar, ly in points:
            d = (ar/particle.archimedes(1))**(1/3)
            w = particle.terminal(d, ar_ly=points)
            self.assertAlmostEqual(particle.ly(w), ly)
            self.assertAlmostEqual(particle.equivalent_diameter(w, ar_ly=points), d)
        curves = {e: [(10, y), (100, 10*y)] for e, y in [(.3, 1), (.6, 4), (.9, 16)]}
        self.assertEqual(chart_voidage(10, 1, curves=curves), .3)
        self.assertAlmostEqual(chart_voidage(20, 16, curves=curves), .75)
        with self.assertRaises(ValueError):
            chart_voidage(10, 17, curves=curves)
        with self.assertRaises(ValueError):
            chart_voidage(10, 1, curves={.2: points, .5: points})

    def test_sphere_and_thickener(self):
        quartz = Settling(2600, 1000, 1e-3)
        self.assertAlmostEqual(quartz.suspension_speed(1e-7)/quartz.stokes(1e-7), 1, places=5)
        self.assertAlmostEqual(thickener_area(80/3.6, 0.08, 0.30, 1000, 0.0005), 32.59, places=2)
        with self.assertRaises(ValueError):
            thickener_area(5, 0.2, 0.15, 1000, 0.001)

    def test_cyclone_mass_and_energy(self):
        speed, diameter, dp = cyclone_size(1.7, 1.1, 160, 740)
        self.assertAlmostEqual(area(diameter)*speed, 1.7)
        self.assertAlmostEqual(dp, 160*1.1*speed**2/2)


class TestFiltration(unittest.TestCase):
    def test_additive_volumes_and_cake_balance(self):
        self.assertAlmostEqual(1/suspension_density(0.10, 3000, 1000), 0.1/3000 + 0.9/1000)
        dry = dry_mass(15000, 0.20, 0.30)
        self.assertAlmostEqual(dry, 4200)
        self.assertAlmostEqual(dry/0.20 - dry/0.70, 15000)
        with self.assertRaises(ValueError):
            dry_mass(1, 0.8, 0.3)

    def test_wash_and_cycle(self):
        self.assertAlmostEqual(press_wash_time(2.5, 20, 2), 2)
        self.assertAlmostEqual(press_wash_time(150, 20, 2, 1/1.5), 80)
        time = wash_exposure(120, 2, 0.03, 1e-4) / 0.35
        self.assertAlmostEqual(120 * math.exp(-0.35*1e-4*time/0.03), 2)
        self.assertAlmostEqual(filtrate_ratio(period=2/3)**2, 1.5)
        self.assertAlmostEqual(filtrate_ratio(surface=9, pressure=9), 27)


class TestCentrifuges(unittest.TestCase):
    def test_annular_pressure(self):
        p = wall_pressure(1100, 0.4, 0.5, 500)
        self.assertAlmostEqual(p, 135707, delta=1)
        self.assertAlmostEqual(wall_pressure(1100, 0.4, 0.5, 1000), 4*p)
        v = ring_speed_limit(88.3e6, 7850, 0.6, 0.01, 1000, 0.4)
        head = wall_pressure(1000, 0.4, 0.6, v*30/(math.pi*0.6))
        self.assertAlmostEqual((7850*v**2 + head*0.6/0.01)/88.3e6, 1)
        self.assertAlmostEqual(factor(0.5, 600), 201.215, delta=0.01)
        with self.assertRaises(ValueError):
            wall_pressure(1100, 0.5, 0.4, 500)

    def test_inertia_and_losses(self):
        drum, full = spin_energy(200, 300, 0.5, 800, 1)
        _, half = spin_energy(200, 300, 0.5, 800, 0.5)
        self.assertAlmostEqual(half/full, 1.5)
        self.assertAlmostEqual((drum+half)/4800, 77.68, delta=0.01)
        low, high = [friction_power(500, 0.07, 0.51, rpm, 1.293, 0.03) for rpm in (400, 800)]
        self.assertAlmostEqual(high[0], low[0]*2)
        self.assertAlmostEqual(high[1], low[1]*8)

    def test_capacity_units_and_duty(self):
        rate = clarifier_capacity(.22, .45, 850, 1.2e-5, .7)
        expected = 2*math.pi*.22*.45*factor(.22, 850)*1.2e-5*.7
        self.assertAlmostEqual(rate / 3600, expected)
        self.assertAlmostEqual(clarifier_capacity(.22, .45, 850, 1.2e-5, .7, .5), rate/2)
        params = (0.18, 0.164, 1600, 1200, 0.7225e-3)
        d = decanter_cut(*params, 3)
        self.assertAlmostEqual(d*1e6, 6.1594, places=4)
        self.assertAlmostEqual(decanter_capacity(*params, 2*d), 12)
        with self.assertRaises(ValueError):
            clarifier_capacity(0.285, 0.4, 1200, 1e-5, 0.45, 1.1)


class TestFluidizationAndMixing(unittest.TestCase):
    def test_bed_inversion_and_mass(self):
        coal = Settling(660, *air_properties(180))
        d = critical_diameter(coal, 0.2, 1e-4, 0.005)
        self.assertAlmostEqual(minimum_speed(coal, d), 0.2)
        eps = voidage(coal, d, 0.4)
        self.assertAlmostEqual(bed_loss(coal, bed_height(0.4, eps), eps), bed_loss(coal, 0.4, 0.4))
        with self.assertRaises(ValueError):
            critical_diameter(coal, 0.2, 0.003, 0.005)

    def test_impeller_power_and_inverses(self):
        self.assertAlmostEqual(mixing_re(900, .03, 2, .5), 15000)
        self.assertAlmostEqual(shaft_power(900, 2, .5, 1), 225)
        law = PowerLaw(6.8, 0.20)
        power = law.power(1000, 0.0004418, 4, 0.5)
        self.assertAlmostEqual(law.speed_for(1000, 0.0004418, power, 0.5), 4)
        self.assertAlmostEqual(law.diameter_for(1000, 0.0004418, 4, power), 0.5)
        laminar = PowerLaw(111, 1)
        self.assertAlmostEqual(laminar.power(850, 10, 2, 0.2), 111*10*2**2*0.2**3)

    def test_diameter_from_chart(self):
        # Synthetic K=10/sqrt(Re), d=0.5 m, Re=250, known analytic solution.
        power = 10/math.sqrt(250) * 1000 * 0.5**5
        points = [(100, 1), (1000, 10/math.sqrt(1000))]
        self.assertAlmostEqual(chart_diameter(1000, 1, 1, power, points), 0.5)
        with self.assertRaises(ValueError):
            chart_diameter(1000, 1, 1, 1e5, points)


if __name__ == "__main__":
    unittest.main()
