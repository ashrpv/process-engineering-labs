"""Component conservation, geometry and independent wash calculations."""

import unittest

import numpy as np

from .equilibrium import Ties, dry, wet
from .leaching import geometric, profile, variable_profile, variable_wash, wash_design
from .stages import Poles, countercurrent, crossflow, full_recycle, pinch


class ExtractionTests(unittest.TestCase):
    def test_dry_yields_and_choice_of_interpolation_basis(self):
        points = [(0, 0, .9, .1), (.4, .2, .8, .25)]
        raw = Ties.from_yields(points, wet_basis=True)
        converted = Ties.from_yields(points, wet_basis=False)
        np.testing.assert_allclose(raw.data[1], [.48, .32, .20, .10, .15, .75])
        np.testing.assert_allclose(converted(.4), [.4, .25, .6, 3])
        for t in (0, .4):
            np.testing.assert_allclose(raw.at_x(t), converted.at_x(t))
        self.assertNotAlmostEqual(raw.at_x(.2)[2], converted.at_x(.2)[2])
        with self.assertRaises(ValueError):
            Ties.from_yields([(0, 0, .9, 0), points[1]], wet_basis=True)

    def test_coordinates(self):
        for point in [(0, 0), (.1, 20), (.8, .03), (1, 1)]:
            np.testing.assert_allclose(dry(wet(*point)), point)
        with self.assertRaises(ValueError):
            dry((0, 0, 100))

    def test_wet_lever_rule(self):
        table = [[90, 0, 10, 5, 0, 95], [70, 20, 10, 5, 15, 80]]
        r, e = np.array([8., 1., 1.]), np.array([1., 1.5, 17.5])
        np.testing.assert_allclose(Ties(table).split(r+e), [r, e])
        with self.assertRaises(ValueError):
            Ties(table).split([90, 10, 0])

    def test_fold_and_impossible_product(self):
        t = Ties([[0, .05, 0, 30], [.2, .07, .64, 5], [.4, .2, .5, 2]])
        self.assertEqual(len(t.at_y(.60)), 2)
        self.assertEqual(len(t.at_y(.64)), 1)
        self.assertEqual(t.at_y(.75), [])
        with self.assertRaises(ValueError):
            Poles(.1, .01, .75, 10).stages(t)

    def test_constant_carriers(self):
        eq = lambda x: 2*x
        contacts = crossflow(eq, 1., 0, 2, .125)
        np.testing.assert_allclose(contacts, [(.5, 1.), (.25, .5), (.125, .25)])
        path = countercurrent(eq, .7, .1, 0, 1)
        np.testing.assert_allclose(path[-1], (.1, .2))
        with self.assertRaises(ValueError):
            countercurrent(eq, .7, .1, 0, 3)

    def test_poles_and_recycle(self):
        # Y=2X, z=0.1, Z=2.1. Chord through F=(0.19,0) has X=0.2.
        t = Ties([[0, .1, 0, 2.1], [.5, .1, 1, 2.1]])
        self.assertAlmostEqual(pinch(t, .19, .8), 6.1)
        p = Poles(.19, .05, .8, 10)
        self.assertAlmostEqual(p.extract(100)*p.top, -(100-p.extract(100))*p.bottom)
        steps = p.stages(t)
        self.assertTrue(steps[-1][0] <= .05 < steps[-2][0])
        self.assertEqual(len(full_recycle(t, .8, .05)), 4)
        self.assertGreater(len(steps), 4)


class WashingTests(unittest.TestCase):
    def test_unit_ratio_and_inversion(self):
        self.assertEqual(geometric(1, 3), 3)
        self.assertAlmostEqual(geometric(1+1e-10, 3), 3)
        np.testing.assert_allclose(profile(4, 1, 1, 1, 3), [3, 2, 1])
        np.testing.assert_allclose(wash_design(4, 1, 1, .75, .75), [1, 3])

    def test_dry_first_stage_and_tail(self):
        q = profile(10, 0, 4, 6, 5)
        self.assertAlmostEqual(2*q[0]+4*q[-1], 10)
        for u,v in zip(q, q[1:]):
            self.assertAlmostEqual(4*u-6*v, 4*q[-1])
        fresh,n = wash_design(10, 0, 4, 1-4*q[-1]/10, q[0]/(1+q[0]))
        self.assertAlmostEqual(fresh, 6)
        self.assertAlmostEqual(n, 5)

    def test_variable_retention_each_stage(self):
        held = lambda w: 1.4+5*w
        w = variable_wash(held, .8, .5, 5.4, 3, (0,.05), .20)
        liquid = [1.3]+[held(x) for x in w]
        overflow = [5.4+h-liquid[-1] for h in liquid]
        for i in range(3):
            incoming = (.8 if i == 0 else liquid[i]*w[i-1])
            incoming += overflow[i+1]*(w+[0])[i+1]
            self.assertAlmostEqual(incoming, (overflow[i]+liquid[i+1])*w[i])
        np.testing.assert_allclose(variable_profile(held, w[-1], 5.4, .20, 3), w)

    def test_reject_invalid_design(self):
        with self.assertRaises(ValueError):
            wash_design(1, 10, 1, .9, .9)
        with self.assertRaises(ValueError):
            profile(10, 0, 2, 1, 5)
