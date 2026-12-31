"""Balance, inversion and domain checks for drying."""

import unittest
from math import log

from ..heat_transfer.exchange import lmtd
from ..heat_transfer.phases import saturation
from .air import Air, loading
from .balances import coil, dry_flow, drying_time, heated, load, moisture, other_gap, reheat_path


class DryingTests(unittest.TestCase):
    def test_same_inventory_for_all_bases(self):
        for basis in [dict(feed=200), dict(dry=90), dict(product=100), dict(water=100)]:
            m = moisture(.55, .1, **basis)
            self.assertAlmostEqual(m.vapor, 100)
            self.assertAlmostEqual(m.feed*.45, m.product*.9)

    def test_partial_pressure_and_volume(self):
        self.assertAlmostEqual(loading(50,100), .622)
        a = Air(40, loading(4000, 1e5), 1e5)
        self.assertAlmostEqual(a.pv, 4000)
        self.assertAlmostEqual(a.v*a.density, 1+a.x)

    def test_air_inversion(self):
        for t,r in [(-8,.85), (15,.4), (30,1), (65,.7), (125,.02)]:
            a = Air.from_rh(t,r)
            self.assertAlmostEqual(Air.from_h_rh(a.h,r).t,t)
            self.assertAlmostEqual(Air.from_h_t(a.h,t).x,a.x)
            self.assertAlmostEqual(Air.from_h_x(a.h,a.x).t,t)
            self.assertAlmostEqual(Air.psychrometer(t,a.wet).x,a.x)
            self.assertAlmostEqual(Air.from_rh(a.dew,1).x,a.x)

    def test_saturated_limit(self):
        for t in (0, 30, 50):
            s = Air.from_rh(t, 1)
            self.assertEqual(s.dew, t)
            self.assertEqual(s.wet, t)
            self.assertAlmostEqual(Air.psychrometer(t,t+1e-13).rh,1)

    def test_mix_and_return(self):
        a,b = Air(20,.01), Air(50,.05)
        c = a.mix(b,.75)
        self.assertAlmostEqual(c.x,.04)
        self.assertAlmostEqual(load(4,c,b),load(1,a,b))
        self.assertAlmostEqual(dry_flow(2,a,b),50)

    def test_drying_periods(self):
        args = (.5,.25,.125)
        self.assertEqual(drying_time(*args,.375,.125),1)
        self.assertEqual(drying_time(*args,.25,.125),2)
        self.assertAlmostEqual(drying_time(*args,.1875,.125),2+log(2))

    def test_log_mean_inverse(self):
        for a,b in [(1,100), (3,3), (10,2), (.004,.0005)]:
            self.assertAlmostEqual(other_gap(lmtd(a,b),b), a)

    def test_coil_closure(self):
        start = Air(19, .008)
        end = heated(start, 3600, 62)
        steam, dt, area = coil(62, start, end, 150000, .04, 42)
        self.assertAlmostEqual(load(3600, start, end), 62)
        self.assertAlmostEqual(steam * .96 * saturation(150000).latent / 3600, 62000)
        self.assertAlmostEqual(area * 42 * dt, 62000)

    def test_reheat_closure(self):
        states = reheat_path(Air(26, .009), 82, .64, 4)
        self.assertEqual(len(states), 9)
        for a, b, c in zip(states[::2], states[1::2], states[2::2]):
            self.assertEqual(a.x, b.x)
            self.assertAlmostEqual(b.h, c.h)
            self.assertAlmostEqual(c.rh, .64)
            self.assertGreater(c.x, b.x)

    def test_domains(self):
        with self.assertRaises(ValueError):
            loading(100,100)
        with self.assertRaises(ValueError):
            Air.psychrometer(10,15)
        with self.assertRaises(ValueError):
            drying_time(.3,.2,.1,.1,.01)
        with self.assertRaises(ValueError):
            moisture(.25,.5,feed=2)
        with self.assertRaises(ValueError):
            coil(10,Air(25,.01),Air(150,.01),2e5)
        with self.assertRaises(ValueError):
            other_gap(0,1)
