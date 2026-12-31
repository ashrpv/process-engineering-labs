"""Independent material, energy and equilibrium checks for evaporation and crystallization."""

import unittest
from importlib.util import find_spec

from ..heat_transfer.phases import saturation
from ..hydraulics.constants import KGF_CM2_TO_PA as at, STANDARD_PRESSURE_PA as atm
from .balances import (
    concentrate, condenser_ratio, contact_outlet, duty, effect_profile,
    evaporation_heat, mixture_cp, outlet_fraction, solution_cp, steam_rate, vapor_rate,
)
from .crystallization import cooling_duty, crystal_mass, mass_fraction
from .properties import (
    Duhring, babo, compound_cp, compress_steam, kistyakovsky, separator_temperature,
    vapor_enthalpy, water_pressure,
)


class TestBalances(unittest.TestCase):
    def test_inverse_mass_flows(self):
        # Each stream determines the other two. The solute flow is 105 kg/h.
        for given in (dict(feed=840), dict(product=300), dict(vapor=540)):
            with self.subTest(given=given):
                b = concentrate(.125, .35, **given)
                self.assertAlmostEqual(b.feed, b.product + b.vapor)
                self.assertAlmostEqual(b.feed * .125, 105)
                self.assertAlmostEqual(b.product * .35, 105)
                self.assertAlmostEqual(outlet_fraction(b.feed, .125, b.vapor), .35)

    def test_multiple_effects(self):
        # 144 kg/h of solute in 360 kg/h of concentrate leaves 840 kg/h to evaporate.
        weights = [3, 5, 4, 2]
        rows = effect_profile(1200, .12, .40, weights)
        remaining = 1200
        for (vapor, fraction), weight in zip(rows, weights, strict=True):
            self.assertAlmostEqual(vapor, 60 * weight)
            remaining -= vapor
            self.assertAlmostEqual(remaining * fraction, 144)
        self.assertAlmostEqual(rows[-1][1], .40)
        self.assertEqual(rows, effect_profile(1200, .12, .40, [6, 10, 8, 4]))

    def test_wet_steam_and_losses(self):
        # A 3600 kg/h feed at 1 kg/s, with half the mass vaporized.
        power = duty(3600, 1800, 4000, 80, 100, 2200000, .05)
        self.assertAlmostEqual(power, (80000+1100000)*1.05)
        wet = steam_rate(power, 2100000, .1)
        self.assertAlmostEqual(wet*.90*2100000/3600, power)
        self.assertAlmostEqual(vapor_rate(power/1.05, 3600, 4000, 80, 100, 2200000), 1800)

    def test_flash(self):
        # Feed cooling alone pays for evaporation.
        w = vapor_rate(0, 1000, 3500, 110, 90, 2e6)
        self.assertAlmostEqual(w, 35)
        self.assertAlmostEqual(duty(1000, w, 3500, 110, 90, 2e6), 0)

    def test_condenser(self):
        # Contact fluxes include the cooling of the condensate.
        ratio = condenser_ratio(2300e3, 70, 10, 30)
        self.assertAlmostEqual(contact_outlet(100*ratio, 100, 10, 70, 2300e3), 30)
        surface = condenser_ratio(2300e3, 70, 10, 30, 65)
        self.assertAlmostEqual(ratio-surface, (65-30)/20)

    def test_impossible_conditions(self):
        with self.assertRaises(ValueError):
            concentrate(.1, .2, feed=500, product=250)
        with self.assertRaises(ValueError):
            outlet_fraction(100, .2, 81)
        with self.assertRaises(ValueError):
            steam_rate(300, 2000, 1)
        with self.assertRaises(ValueError):
            vapor_rate(0, 100, 3000, 10, 50, 2300e3)
        with self.assertRaises(ValueError):
            contact_outlet(1, 1, 15, 60, 2300e3)
        with self.assertRaises(ValueError):
            solution_cp(.4)


class TestProperties(unittest.TestCase):
    def test_heat_capacities(self):
        data = dict(A=12, B=18)
        cp = compound_cp(84, dict(A=2, B=1), contributions=data)
        self.assertAlmostEqual(cp, 500)
        self.assertAlmostEqual(solution_cp(.25, cp, 4000), 3125)
        self.assertAlmostEqual(mixture_cp([(1, 3000), (3, 4000)]), 3750)
        self.assertAlmostEqual(kistyakovsky(150, 100), 2*kistyakovsky(150, 200))
        with self.assertRaises(ValueError):
            compound_cp(50, dict(C=1), contributions=data)

    def test_duhring(self):
        line = Duhring((40, 15), (160, 105))
        self.assertAlmostEqual(line.slope, .75)
        self.assertAlmostEqual(line.boiling(line.reference(130)), 130)
        self.assertGreater(line.latent(60, 2e6, 90), 0)
        identity = Duhring((0, 0), (10, 10))
        self.assertAlmostEqual(identity.latent(50, 2300e3, 18), 2300e3)
        with self.assertRaises(ValueError):
            Duhring((1, 2), (1, 3))

    @unittest.skipUnless(find_spec("CoolProp"), "CoolProp is optional for mass balances")
    def test_steam(self):
        self.assertAlmostEqual(babo(104, atm), 104)
        pressure = 62000
        boiling = babo(104, pressure)
        self.assertAlmostEqual(water_pressure(boiling) / pressure, water_pressure(104) / atm)
        t = separator_temperature(pressure, 3.75)
        self.assertLess(water_pressure(t), pressure)
        self.assertAlmostEqual(water_pressure(t + 3.75), pressure, delta=.01)
        with self.assertRaises(ValueError):
            separator_temperature(pressure, -.5)
        self.assertEqual(compress_steam(at, at), 0)
        self.assertAlmostEqual(compress_steam(at, 2*at), 127600, delta=200)

    @unittest.skipUnless(find_spec("CoolProp"), "CoolProp needed for steam properties")
    def test_hourly_steam_basis(self):
        hot = saturation(250000)
        heat = evaporation_heat(vapor_enthalpy(atm), 101, 4200)
        q = duty(800, 350, 3800, 25, 101, heat)
        steam = steam_rate(q, hot.latent, .02)
        self.assertAlmostEqual(steam*.98*hot.latent, 800*3800*76+350*heat, delta=1e-5)
        self.assertAlmostEqual(steam/3600, q/(.98*hot.latent))


class TestCrystallization(unittest.TestCase):
    def test_hydrate(self):
        # A 200 kg batch splits into 50 kg of hydrate and 150 kg of mother liquor.
        # A dihydrate, with 144 g of dry salt per 180 g of crystals.
        xc, xm = 144/180, mass_fraction(1.25, 144)
        self.assertAlmostEqual(xm, 180/1180)
        x0 = (50*xc+150*xm)/200
        self.assertAlmostEqual(crystal_mass(200, x0, xm, xc), 50)
        self.assertEqual(crystal_mass(200, xm, xm, xc), 0)
        with self.assertRaises(ValueError):
            crystal_mass(200, .1, xm, xc)

    def test_evaporative_crystallization(self):
        crystals = crystal_mass(1000, .4, .25, evaporated=100)
        self.assertAlmostEqual(crystals+(900-crystals)*.25, 400)
        q = cooling_duty(1000, 3000, 50, crystals, 90000, 100, 2300e3)
        self.assertAlmostEqual(q*3600, 150e6+21e6-230e6)
        with self.assertRaises(ValueError):
            cooling_duty(1000, 3000, 50, crystals, 90000, 100)


if __name__ == "__main__":
    unittest.main()
