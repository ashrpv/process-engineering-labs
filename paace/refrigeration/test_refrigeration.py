"""Independent checks for compression, throttling and cryogenic cycles."""

import unittest

from ..hydraulics.constants import KGF_CM2_TO_PA as AT
from .cycles import carnot, compression, drive_power, isentropic_work
from .liquefaction import (
    compression_work, expander_cycle, h, isentropic_drop, linde, liquid_h, recycle, throttle,
)


class CycleTests(unittest.TestCase):
    def test_carnot_and_drive(self):
        self.assertAlmostEqual(carnot(-23.15,26.85),5)
        self.assertAlmostEqual(drive_power(50,.8,.9,1,1)*.8*.9,50)

    def test_compression_work(self):
        for gas,wet in [("Ammonia",False), ("CO2",False), ("R12",True)]:
            c = compression(gas,-15,30,wet=wet)
            self.assertLess(c.cop,carnot(-15,30))
            self.assertAlmostEqual(isentropic_work(gas,c),c.work,places=4)
            self.assertAlmostEqual(c.h2-c.h3,c.cooling+c.work)

    def test_subcooling(self):
        c = compression("Ammonia",-15,25)
        d = compression("Ammonia",-15,25,20)
        self.assertGreater(d.cop,c.cop)
        self.assertAlmostEqual(d.work,c.work)
        self.assertAlmostEqual(d.suction(100)*d.volumetric,360000)
        self.assertLess(d.suction(100),c.suction(100))

    def test_throttle(self):
        for t in (220,300):
            out = throttle(t,50*AT,AT)
            self.assertLess(out,t)
            self.assertAlmostEqual(h(out,AT),h(t,50*AT),places=5)

    def test_recycle_limit(self):
        c = recycle(294, 165*AT, 38*AT, 1)
        d = linde(294, 165*AT)
        self.assertAlmostEqual(c.fraction, d.fraction)
        self.assertAlmostEqual(c.work, d.work)

    def test_losses(self):
        a, b = (linde(294, 165*AT, loss=loss) for loss in (0, 7))
        self.assertAlmostEqual((a.fraction - b.fraction) * (h(294, AT) - liquid_h()), 7)
        self.assertGreater(b.energy, a.energy)

    def test_chiller(self):
        p, t, tc = 165*AT, 294, 235
        c = linde(t, p, precool=tc, chiller=5400)
        q = h(tc, AT) - h(tc, p) - (h(t, AT) - h(t, p)) + c.fraction*(h(t, AT) - h(tc, AT))
        self.assertAlmostEqual(c.work - compression_work(t, 165), q*3600/5400)

    def test_expander_recovery(self):
        args = (292, 32*AT, 214, AT, .7, .74, 6)
        a, b = (expander_cycle(*args, recovery=r) for r in (0, .6))
        self.assertEqual(a.fraction, b.fraction)
        self.assertAlmostEqual(a.work - b.work, .42 * isentropic_drop(214, 32*AT, AT))
        self.assertLess(b.energy, a.energy)
        with self.assertRaises(ValueError):
            expander_cycle(*args, recovery=.75)

    def test_domains(self):
        with self.assertRaises(ValueError):
            carnot(20,10)
        with self.assertRaises(ValueError):
            compression("R12",-15,30,35)
        with self.assertRaises(ValueError):
            linde(300,5*AT,loss=100)
        with self.assertRaises(ValueError):
            linde(300,50*AT,precool=240)
