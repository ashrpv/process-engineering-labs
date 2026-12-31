"""Balances, limits and independent checks of heat transfer correlations."""

import math
import unittest
from importlib.util import find_spec

from .convection import (
    air_coefficient, air_plate, coil_factor, falling_film, free_horizontal,
    heated_air, mixed_tube, rayleigh, tube_flow, turbulent,
)
from .exchange import (
    cylinder_resistance, lmtd, one_shell_pass, overall, pipe_loss,
    plane_resistance, required_area, room_loss, surface_flux, tube_conductance,
)
from .phases import (
    Saturation, boiling_factor, coolant_rate, nucleate_boiling, saturation, steam_bundle,
    steam_duty, vertical_condensation,
)
from .properties import Fluid, air, liquid_conductivity, liquid_state, methanol, toluene, water


class TestHeatTransfer(unittest.TestCase):
    def test_layers(self):
        a, b = (.030, .047), (.040, .098)
        self.assertEqual(plane_resistance([a, b]), plane_resistance([b, a]))
        first, d = cylinder_resistance(.060, [a, b])
        second, _ = cylinder_resistance(.060, [b, a])
        self.assertAlmostEqual(d, .2)
        self.assertAlmostEqual(first / second, 1.23, delta=.001)
        # A split layer must be equivalent to one layer of the same material.
        whole, _ = cylinder_resistance(.1, [(.05, 2)])
        split, _ = cylinder_resistance(.1, [(.01, 2), (.04, 2)])
        self.assertAlmostEqual(whole, split)
        self.assertAlmostEqual(whole, math.log(2)/(4*math.pi))

    def test_area_basis(self):
        k = overall(150, 500)
        kl = tube_conductance(.03, .03, 50, 1/150, 1/500)
        self.assertAlmostEqual(k, kl/(.03*math.pi))
        self.assertAlmostEqual(required_area(3000, k, 25)*k*25, 3000)
        kl = tube_conductance(.03, .05, 50, 1/150, 1/500)
        q = kl * 60
        drops = q/(150*.03*math.pi) + q/(500*.05*math.pi) + q*math.log(5/3)/(100*math.pi)
        self.assertAlmostEqual(drops, 60)

    def test_room_and_pipe_balance(self):
        # Fix the exposed surface at 37 °C and construct the hot side by conduction.
        resistance = .24
        expected = (9.74 + .07*15) * 15
        hot = 37 + expected*resistance
        t, q = room_loss(hot, 22, resistance)
        self.assertAlmostEqual(t, 37)
        self.assertAlmostEqual(q, expected)
        self.assertAlmostEqual(q, (hot - t) / resistance)
        self.assertEqual(room_loss(22, 22, .1), (22, 0))

        t, flux = pipe_loss(115, 18, .064, [(.032, .052)])
        self.assertAlmostEqual(flux, (115 - t)*2*math.pi*.052/math.log(2))
        self.assertAlmostEqual(flux, math.pi*.128*surface_flux(t - 18))
        bare = pipe_loss(115, 18, .064, [])[1]
        self.assertAlmostEqual(bare, math.pi*.064*surface_flux(97))
        self.assertLess(flux, bare)

    def test_mean_temperature(self):
        self.assertEqual(lmtd(8, 8), 8)
        self.assertEqual(lmtd(0, 100), 0)
        self.assertAlmostEqual(lmtd(10, 10.0000000001), 10.00000000005, places=12)
        self.assertAlmostEqual(lmtd(12, 42), lmtd(42, 12))
        self.assertAlmostEqual(one_shell_pass(120, 120, 20, 90), lmtd(100, 30))
        # Verify the specified endpoints via the one-shell effectiveness equation.
        hot_in, hot_out, cold_in, cold_out = 138, 78, 18, 54
        dt = one_shell_pass(hot_in, hot_out, cold_in, cold_out)
        hot_drop = hot_in - hot_out
        ratio = (cold_out - cold_in) / hot_drop
        z = math.hypot(1, ratio)
        eps = 2 / (1 + ratio + z/math.tanh(z*hot_drop/(2*dt)))
        drop = (hot_in - cold_in) * eps
        self.assertAlmostEqual(hot_in - drop, hot_out)
        self.assertAlmostEqual(cold_in + drop*ratio, cold_out)
        with self.assertRaises(ValueError):
            one_shell_pass(100, 20, 10, 90)

    def test_properties(self):
        # A molar density of 27 kmol/m³ has an exact cube root.
        self.assertAlmostEqual(liquid_conductivity(3200, 1080, 40, True), 3.58e-8 * 3200 * 1080 * 3)
        self.assertAlmostEqual(water(20).pr, 7, delta=.02)
        from CoolProp.CoolProp import PropsSI

        for name, function in [('Methanol', methanol), ('Toluene', toluene), ('Water', water)]:
            actual = function(32)
            expected = PropsSI('Prandtl', 'T', 305.15, 'P', 101325, name)
            self.assertAlmostEqual(actual.pr, expected)
        with self.assertRaises(ValueError):
            methanol(95)
        with self.assertRaises(ValueError):
            water(-1)

    def test_turbulent_air(self):
        dt, w, h = heated_air(.96, 101325, 80, .032, 18, 63, 108)
        self.assertAlmostEqual(dt, 45 / math.log(2))
        gas = air(108 - dt)
        self.assertAlmostEqual(gas.rho*w, 1.293*tube_flow(.96, 80, .032))
        self.assertAlmostEqual(h*.032/gas.k, .018*(w*.032/gas.nu)**.8)
        self.assertGreater(air_coefficient(air(60), 10, .025, baffled=True),
                           air_coefficient(air(60), 10, .021))
        self.assertAlmostEqual(turbulent(20000, 4)/turbulent(10000, 4), 2**.8)
        self.assertAlmostEqual(coil_factor(.05, .4), 1.4425)
        with self.assertRaises(ValueError):
            air_plate(air(30), 1, .2)

    def test_tube_correlations(self):
        liquid = Fluid(1000, 3600, .004, .6, .0003)
        args = (.016, 12, .0032)
        eq, re, ra, nu = mixed_tube(liquid, .15, *args, length=2.4)
        self.assertEqual(eq, "developing")
        self.assertLess(ra, 8e5)
        self.assertAlmostEqual(re, 600)
        # Re × Pr × d/L = 600 × 24 × .016 / 2.4.
        self.assertAlmostEqual(nu, 1.55 * 96**(1/3) * 1.25**.14)
        self.assertEqual(mixed_tube(liquid, .015, *args, length=2.4)[-1], 3.66)
        with self.assertRaisesRegex(ValueError, "transition"):
            mixed_tube(liquid, .75, *args, length=2.4)

    def test_mixed_flow_regimes(self):
        liquid = Fluid(900, 2000, .00072, .15, .001)
        args = (.024, -16, .0009)
        self.assertEqual(mixed_tube(liquid, .05, *args, length=3.6)[0], "mixed")
        self.assertEqual(mixed_tube(liquid, .05, *args, opposed=True)[0], "opposing")
        self.assertEqual(mixed_tube(liquid, .15, *args)[0], "high_re")
        self.assertEqual(mixed_tube(liquid, .004, *args, length=3.6)[0], "low_graetz")
        with self.assertRaisesRegex(ValueError, "Graetz"):
            mixed_tube(liquid, .008, *args, length=3.6)

    def test_natural_convection_and_film(self):
        f, wall = water(32), water(48)
        self.assertEqual(rayleigh(f, .042, 16), rayleigh(f, .042, -16))
        h = free_horizontal(f, wall, .042, 16)
        self.assertAlmostEqual(h/free_horizontal(f, wall, .042, 8), 2**.25)
        params = (f.rho, f.mu, f.k, f.pr)
        for rate, exponent in [(.05, -1/3), (1, 0)]:
            re, _, h1 = falling_film(1, rate, *params)
            h2 = falling_film(2, rate, *params)[2]
            self.assertAlmostEqual(re, 4*rate/f.mu)
            self.assertAlmostEqual(h2/h1, 2**exponent)

    def test_phase_changes(self):
        sat = Saturation(145, 2100000, 0, 0)
        flow = coolant_rate(sat, 2, 4200, 40, 5)
        self.assertAlmostEqual(flow*4200*100, 2*sat.latent)
        with self.assertRaises(ValueError):
            coolant_rate(sat, 2, 4200, 140, 5)
        self.assertEqual(steam_duty(sat, 150), 0)
        self.assertEqual(steam_duty(sat, 150, 250), 214000)
        self.assertEqual(steam_duty(sat, 145, quality=.94), .94*sat.latent)

    def test_condensation_scaling(self):
        # The product of diameter and temperature drop is 0.5**4.
        base = steam_bundle(.025, 2.5, 6800, 1)
        self.assertAlmostEqual(base, 1.28 * 6800 / .5)
        corrected = steam_bundle(.025, 2.5, 6800, .8, .9)
        self.assertAlmostEqual(corrected / base, .72)
        self.assertAlmostEqual(steam_bundle(.025, 40, 6800, 1), base / 2)
        params = (.019, 144, 820, .00045, .16)
        self.assertAlmostEqual(vertical_condensation(4, *params), vertical_condensation(.5, *params)/2)

    def test_nucleate_boiling(self):
        # The phase density ratio vapor / (liquid - vapor) is 1/512.
        b = boiling_factor(1026, 2)
        self.assertAlmostEqual(b, .075 + .75/64)
        k, nu, sigma, temperature = .54, .48e-6, .052, 126
        h = nucleate_boiling(b, k, nu, sigma, temperature, 9)
        flux = h * 9
        self.assertAlmostEqual(h, b * ((k * flux)**2 / (nu * sigma * 399.15))**(1/3))
        self.assertAlmostEqual(nucleate_boiling(b, k, nu, sigma, temperature, 18), 4*h)
        with self.assertRaises(ValueError):
            nucleate_boiling(b, k, nu, sigma, temperature, 0)

    @unittest.skipUnless(find_spec("CoolProp"), "CoolProp is optional for module tests")
    def test_saturation(self):
        sat = saturation(101325)
        self.assertAlmostEqual(sat.temperature, 100, delta=.1)
        self.assertAlmostEqual(sat.latent/(sat.vapor_entropy-sat.liquid_entropy),
                               sat.temperature+273.15, places=5)
        self.assertLess(saturation(60*98100, "CO2").temperature, saturation(6e6, "CO2").temperature)
        self.assertAlmostEqual(liquid_state("Water", 25).rho, water(25).rho, delta=.1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            cylinder_resistance(.1, [(-.01, .04)])
        with self.assertRaises(ValueError):
            room_loss(200, 15, 0)
        with self.assertRaises(ValueError):
            turbulent(5000, 5)
        with self.assertRaises(ValueError):
            boiling_factor(1, 2)
        with self.assertRaises(ValueError):
            lmtd(-1, 3)


if __name__ == "__main__":
    unittest.main()
