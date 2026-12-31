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
    def test_stokes_force_balance(self):
        particle = Settling(1850, 950, .0024)
        diameter = 32e-6
        speed = particle.stokes(diameter)
        drag = 3 * math.pi * particle.mu * diameter * speed
        weight = (particle.solid - particle.fluid) * g * math.pi * diameter**3 / 6
        self.assertAlmostEqual(drag / weight, 1)
        self.assertAlmostEqual(particle.stokes_diameter(speed), diameter, places=12)
        self.assertAlmostEqual(particle.stokes(2*diameter) / speed, 4)
        self.assertAlmostEqual(particle.stokes(diameter, 2*g) / speed, 2)

    def test_air_properties(self):
        self.assertAlmostEqual(air_properties(0)[0], 1.293)
        self.assertLess(air_properties(30)[1], air_properties(120)[1])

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
        particle = Settling(2100, 990, .0014)
        self.assertAlmostEqual(particle.suspension_speed(1e-7)/particle.stokes(1e-7), 1, places=5)
        # 12 kg/s of feed yields 3 kg/s of sludge and 9 kg/s of clarified liquid.
        self.assertAlmostEqual(thickener_area(12, .06, .24, 1000, .0006), 15)
        with self.assertRaises(ValueError):
            thickener_area(5, 0.2, 0.15, 1000, 0.001)

    def test_cyclone_mass_and_energy(self):
        speed, diameter, dp = cyclone_size(.84, 1.18, 96, 768)
        self.assertAlmostEqual(speed, 4)
        self.assertAlmostEqual(area(diameter)*speed, .84)
        self.assertAlmostEqual(dp, 96*1.18*speed**2/2)


class TestFiltration(unittest.TestCase):
    def test_additive_volumes_and_cake_balance(self):
        self.assertAlmostEqual(1/suspension_density(.25, 2400, 960), .25/2400 + .75/960)
        # 800 kg of slurry produces 160 kg of cake and 640 kg of filtrate.
        dry = dry_mass(640, .125, .375)
        self.assertAlmostEqual(dry, 100)
        self.assertAlmostEqual(dry/.125 - dry/.625, 640)
        with self.assertRaises(ValueError):
            dry_mass(1, 0.8, 0.3)

    def test_wash_and_cycle(self):
        duration = press_wash_time(36, 48, 3)
        self.assertAlmostEqual(duration, 18)
        self.assertAlmostEqual(press_wash_time(36, 48, 3, .8), .8*duration)
        self.assertEqual(press_wash_time(36, 48, 0), 0)

    def test_wash_exposure(self):
        # A fourfold dilution takes twice the exposure of a twofold dilution.
        exposure = wash_exposure(64, 16, .024, .0002)
        self.assertAlmostEqual(exposure, 2 * wash_exposure(64, 32, .024, .0002))
        self.assertAlmostEqual(64 * math.exp(-exposure * .0002 / .024), 16)

    def test_filter_capacity_scaling(self):
        self.assertAlmostEqual(filtrate_ratio(period=2/3)**2, 1.5)
        self.assertAlmostEqual(filtrate_ratio(surface=9, pressure=9), 27)


class TestCentrifuges(unittest.TestCase):
    def test_annular_pressure(self):
        rho, inner, outer = 970, .18, .32
        p = wall_pressure(rho, inner, outer, 720)
        # The radial acceleration is linear in radius.
        mean_acceleration = (24*math.pi)**2 * (outer + inner) / 2
        self.assertAlmostEqual(p, rho * mean_acceleration * (outer - inner))
        self.assertAlmostEqual(wall_pressure(rho, inner, outer, 1440), 4*p)
        v = ring_speed_limit(72e6, 7800, outer, .008, rho, inner)
        head = wall_pressure(rho, inner, outer, v*30/(math.pi*outer))
        self.assertAlmostEqual((7800*v**2 + head*outer/.008)/72e6, 1)
        self.assertAlmostEqual(factor(outer, 720)*g, outer*(24*math.pi)**2)
        with self.assertRaises(ValueError):
            wall_pressure(rho, outer, inner, 720)

    def test_inertia_and_losses(self):
        drum, full = spin_energy(95, 140, .3, 900, 1)
        _, half = spin_energy(95, 140, .3, 900, .5)
        rim_speed = 2*math.pi*.3*15
        self.assertAlmostEqual(drum, 95*rim_speed**2/2)
        self.assertAlmostEqual(full, 140*rim_speed**2/4)
        self.assertAlmostEqual(half/full, 1.5)
        low, high = [friction_power(235, .042, .31, rpm, 1.18, .016) for rpm in (450, 900)]
        self.assertAlmostEqual(high[0], low[0]*2)
        self.assertAlmostEqual(high[1], low[1]*8)

    def test_capacity_units_and_duty(self):
        rate = clarifier_capacity(.22, .45, 850, 1.2e-5, .7)
        expected = 2*math.pi*.22*.45*factor(.22, 850)*1.2e-5*.7
        self.assertAlmostEqual(rate / 3600, expected)
        self.assertAlmostEqual(clarifier_capacity(.22, .45, 850, 1.2e-5, .7, .5), rate/2)
        # At a 10 µm cut, the capacity is 3.5 × .20² × .25 × 1000 × .02² / .001.
        params = (.20, .25, 2000, 1000, .001)
        d = decanter_cut(*params, 14)
        self.assertAlmostEqual(d*1e6, 10)
        self.assertAlmostEqual(decanter_capacity(*params, 2*d), 56)
        with self.assertRaises(ValueError):
            clarifier_capacity(.22, .45, 850, 1.2e-5, .7, 1.1)


class TestFluidizationAndMixing(unittest.TestCase):
    def test_bed_inversion_and_mass(self):
        particles = Settling(1450, *air_properties(65))
        onset, height = .14, .72
        d = critical_diameter(particles, onset, 5e-5, .002)
        self.assertAlmostEqual(minimum_speed(particles, d), onset)
        eps = voidage(particles, d, 1.8*onset)
        self.assertGreater(eps, .4)
        expanded = bed_height(height, eps)
        self.assertAlmostEqual(expanded * (1 - eps), height * .6)
        self.assertAlmostEqual(bed_loss(particles, expanded, eps), bed_loss(particles, height, .4))
        with self.assertRaises(ValueError):
            critical_diameter(particles, onset, .002, .004)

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
