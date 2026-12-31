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
        t, q = room_loss(120, 20, .045/.12)
        self.assertAlmostEqual(q, 215, places=2)
        self.assertAlmostEqual(q, (120-t)*.12/.045)
        t, flux = pipe_loss(143, 15, .051, [(.04, .093)])
        self.assertAlmostEqual(flux, (143-t)*2*math.pi*.093/math.log(131/51))
        self.assertAlmostEqual(flux, math.pi*.131*surface_flux(t-15))
        self.assertAlmostEqual(pipe_loss(143, 15, .051, [])[1]/flux, 5.51, delta=.01)
        self.assertEqual(room_loss(20, 20, .1), (20, 0))

    def test_mean_temperature(self):
        self.assertEqual(lmtd(8, 8), 8)
        self.assertEqual(lmtd(0, 100), 0)
        self.assertAlmostEqual(lmtd(10, 10.0000000001), 10.00000000005, places=12)
        self.assertAlmostEqual(lmtd(12, 42), lmtd(42, 12))
        self.assertAlmostEqual(one_shell_pass(120, 120, 20, 90), lmtd(100, 30))
        # Verify the specified endpoints via the one-shell effectiveness equation.
        dt = one_shell_pass(106, 30, 10, 34)
        ratio = 24/76
        z = math.hypot(1, ratio)
        eps = 2/(1 + ratio + z/math.tanh(z*76/(2*dt)))
        self.assertAlmostEqual(106-96*eps, 30)
        self.assertAlmostEqual(10+96*eps*ratio, 34)
        with self.assertRaises(ValueError):
            one_shell_pass(100, 20, 10, 90)

    def test_properties(self):
        self.assertAlmostEqual(liquid_conductivity(3390, 1189, 21.7, True), .548, delta=.001)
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
        dt, w, h = heated_air(1.7, 101325, 128, .039, 10, 70, 130)
        self.assertAlmostEqual(dt, 60 / math.log(2))
        gas = air(130-dt)
        self.assertAlmostEqual(gas.rho*w, 1.293*tube_flow(1.7, 128, .039))
        self.assertAlmostEqual(h*.039/gas.k, .018*(w*.039/gas.nu)**.8)
        self.assertGreater(air_coefficient(air(60), 10, .025, baffled=True),
                           air_coefficient(air(60), 10, .021))
        self.assertAlmostEqual(turbulent(20000, 4)/turbulent(10000, 4), 2**.8)
        self.assertAlmostEqual(coil_factor(.05, .4), 1.4425)
        with self.assertRaises(ValueError):
            air_plate(air(30), 1, .2)

    def test_tube_correlations(self):
        brine = Fluid(1246, 2861, .008132, .467, .000361)
        eq, re, ra, nu = mixed_tube(brine, .1, .021, 10, .006269, length=3)
        self.assertEqual(eq, "developing")
        self.assertLess(ra, 8e5)
        self.assertAlmostEqual(re, 322, delta=1)
        # Independently cancel viscosity in Re*Pr before computing Graetz.
        gz = .1*.021**2*1246*2861/(3*.467)
        self.assertAlmostEqual(nu, 1.55*gz**(1/3)*(.008132/.006269)**.14)
        self.assertEqual(mixed_tube(brine, .01, .021, 10, .006269, length=4)[-1], 3.66)
        with self.assertRaisesRegex(ValueError, "transition"):
            mixed_tube(brine, 1.24, .021, 10, .006269, length=4)
        # Same flow and properties, different direction relative to buoyancy.
        f = Fluid(858, 1760, .492e-3, .144, 1.26e-3)
        self.assertEqual(mixed_tube(f, .05, .021, -20, .56e-3, length=4)[0], "mixed")
        self.assertEqual(mixed_tube(f, .05, .021, -20, .56e-3, opposed=True)[0], "opposing")
        self.assertEqual(mixed_tube(f, .11, .021, -20, .56e-3)[0], "high_re")
        self.assertEqual(mixed_tube(f, .005, .021, -20, .56e-3, length=4)[0], "low_graetz")

    def test_natural_convection_and_film(self):
        f = water(25)
        self.assertEqual(rayleigh(f, .076, 20), rayleigh(f, .076, -20))
        wall = water(45)
        h = free_horizontal(f, wall, .076, 20)
        self.assertAlmostEqual(h/free_horizontal(f, wall, .076, 10), 2**.25)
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
        h = steam_bundle(.038, 8, 7490, .65, .6)
        self.assertAlmostEqual(h, 5035, delta=1)
        a = vertical_condensation(1, .025, 261, 751, .000337, .204)
        self.assertAlmostEqual(vertical_condensation(8, .025, 261, 751, .000337, .204), a/2)
        # Check the implicit and explicit forms of the boiling relation.
        b = boiling_factor(777, 2.9)
        self.assertAlmostEqual(b, .093, delta=.0002)
        nu = .000251/777
        h = nucleate_boiling(b, .116, nu, .01835, 110, 18.5)
        self.assertAlmostEqual(h, 1630, delta=10)
        self.assertAlmostEqual(h, b*((.116*h*18.5)**2/(nu*.01835*383.15))**(1/3))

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
