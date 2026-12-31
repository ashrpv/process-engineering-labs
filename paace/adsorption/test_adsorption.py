"""Independent balances for adsorption."""

import unittest
from math import sqrt

from .beds import breakthrough, fixed_bed, heat_of_uptake, solid_speed, transfer_point


class AdsorptionTests(unittest.TestCase):
    def test_inventory(self):
        charge, area, time = fixed_bed(32, .08, 400, 2, .4, .02)
        self.assertEqual(charge, 400)
        self.assertEqual(area, .5)
        self.assertEqual(time, 8000)

    def test_time_units(self):
        service, lost = breakthrough(1, 4, .01, 100, 400)
        self.assertEqual((service, lost), (23, 2))
        sec = breakthrough(1, 4/60, .01, 100, 400*sqrt(60))
        self.assertAlmostEqual(sec[0], 60*service)
        self.assertAlmostEqual(sec[1], 60*lost)

    def test_pore_volume(self):
        a,b = (20, 100, 800, 80), (20, 50, 500, 100)
        p,q = transfer_point(50, .4, a,b)
        self.assertAlmostEqual(p, 12.5)
        self.assertAlmostEqual(q, .25)
        self.assertEqual(transfer_point(p,q,b,a), (50,.4))

    def test_flux(self):
        speed = solid_speed(.5, .15, .05, 200)
        self.assertAlmostEqual(speed*200, .05)

    def test_heat_extensive(self):
        q,total = heat_of_uptake(4, 100, 40, 3.2, .87)
        self.assertAlmostEqual(q, 3.2*22.4**.87)
        self.assertAlmostEqual(heat_of_uptake(12,300,40,3.2,.87)[1], 3*total)

    def test_domains(self):
        with self.assertRaises(ValueError):
            fixed_bed(1, .2, 0, 1, 1, .01)
        with self.assertRaises(ValueError):
            breakthrough(.001, 4, .01, 100, 400)
        with self.assertRaises(ValueError):
            solid_speed(1, .1, .2, 100)
