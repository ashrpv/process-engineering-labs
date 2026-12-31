"""Independent identities for binary phase and column balances."""

import unittest
from math import log

from .column import Column, column_duties, minimum_reflux, products
from .equilibrium import Equilibrium, binary_at_pressure, bubble, mass, mole, steam_per_kg


class DistillationTests(unittest.TestCase):
    def test_fraction_round_trip(self):
        for x in [0, .1, .9, 1]:
            self.assertAlmostEqual(mole(mass(x, 18, 60), 18, 60), x)
        with self.assertRaises(ValueError):
            mole(-.1, 18, 60)

    def test_steam_uses_pressure_difference_before_saturation_factor(self):
        # Equal partial pressures give one mole of steam per mole of solute.
        full = steam_per_kg(96, 48, 1, 72)
        self.assertAlmostEqual(full, .25)
        self.assertAlmostEqual(steam_per_kg(96, 48, .8, 72), full/.8)
        self.assertAlmostEqual(steam_per_kg(144, 48, .8, 72), 2*full/.8)
        with self.assertRaises(ValueError):
            steam_per_kg(40, 48, .8, 72)

    def test_raoult_inverse(self):
        pressure, y = bubble([.25, .75], [800, 200])
        x, y1 = binary_at_pressure(pressure, 800, 200)
        self.assertAlmostEqual(x, .25)
        self.assertAlmostEqual(y1, y[0])
        self.assertAlmostEqual(sum(y), 1)
        with self.assertRaises(ValueError):
            binary_at_pressure(900, 800, 200)
        with self.assertRaises(ValueError):
            bubble([.1, .7], [800, 200])

    def test_rayleigh_closed_form_and_balance(self):
        # y = 2x on the entire interval, hence I = ln(xF/xW).
        for smooth in (False, True):
            eq = Equilibrium([0, .25, .5], [0, .5, 1], smooth=smooth)
            integral, w, d, xd = eq.rayleigh(100, .4, .1)
            self.assertAlmostEqual(integral, log(4))
            self.assertAlmostEqual(w, 25)
            self.assertAlmostEqual(w*.1+d*xd, 40)
            self.assertAlmostEqual(eq.liquid(.6), .3)
            with self.assertRaises(ValueError):
                eq.rayleigh(100, .4, 0)
            with self.assertRaises(ValueError):
                eq(.6)

    def test_lines_and_products(self):
        c = Column.from_lines(.75, .225, 1.25, -.025)
        self.assertAlmostEqual(c.xf, .5)
        self.assertAlmostEqual(c.upper(.5), 1.25*.5-.025)
        d, w = products(100, c.xf, c.xd, c.xw)
        self.assertAlmostEqual(d+w, 100)
        self.assertAlmostEqual(d*c.xd+w*c.xw, 50)
        self.assertAlmostEqual(c(c.xw), c.xw)
        self.assertAlmostEqual(c(c.xd), c.xd)

    def test_stage_geometry(self):
        eq = Equilibrium([0, .5, 1], [0, .75, 1])
        c = Column(.9, .5, .1, 2)
        n, path = c.steps(eq)
        self.assertGreater(c.steps(eq, lambda x: .7)[0], n)
        for (x0, y0), (x, y) in zip(path[::2], path[1::2]):
            self.assertAlmostEqual(y0, y)
            self.assertAlmostEqual(y, eq(x))
            self.assertAlmostEqual(y0, c(x0))
            self.assertLess(x, x0)
        self.assertLessEqual(path[-1][0], c.xw)
        with self.assertRaises(ValueError):
            Column(.9, .5, .1, minimum_reflux(.5, .9, .75)).steps(eq)

    def test_energy_reference_invariance(self):
        qd, qk = column_duties(360, 720, 2, 1e6, 100, 200, 300, .1)
        self.assertAlmostEqual(qd, 300000)
        self.assertAlmostEqual(qk, 1.1*(qd+50))
        self.assertEqual((qd, qk), column_duties(360, 720, 2, 1e6, 0, 100, 200, .1))
