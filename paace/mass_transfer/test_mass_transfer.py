"""Material balances, limiting cases and independent checks of mass transfer."""

import unittest
from importlib.util import find_spec
from math import ceil, log, pi

from ..hydraulics.constants import GRAVITY, KGF_CM2_TO_PA
from ..hydraulics.correlations import interpolate
from .absorption import OperatingLine, htu, ideal_diameter, tray_section
from .composition import (
    additive_density, binary_mole_fraction, condensation, fraction, log_pressure,
    ratio, raoult, vapor_pressure,
)
from .transport import (
    gas_diffusivity, gas_film, liquid_film, liquid_htu, overall_gas, scale_diffusivity,
)


class TestComposition(unittest.TestCase):
    def test_fraction_bases(self):
        for x in (0, .02, .75, .99999):
            self.assertAlmostEqual(fraction(ratio(x)), x)
        # 2 kmol A and 3 kmol B in a cubic metre, for either ordering of masses.
        for ma, mb in [(2, 146), (28, 28), (146, 2)]:
            self.assertAlmostEqual(binary_mole_fraction(2, 2*ma+3*mb, ma, mb), .4)
        with self.assertRaises(ValueError):
            binary_mole_fraction(2, 10, 78, 28)
        with self.assertRaises(ValueError):
            ratio(1)

    def test_equal_volumes(self):
        rho = additive_density([(800/40, 40, 800), (1100/55, 55, 1100)])
        self.assertAlmostEqual(rho, 950)

    def test_condensation_with_inert(self):
        # Initially 1 mol vapor + 4 mol inert. After cooling, 0.5 + 4 mol.
        self.assertAlmostEqual(condensation(.2, 1, 9), .5)
        self.assertEqual(condensation(.2, 2, 9), 0)
        self.assertEqual(condensation(.2, 0, 9), 1)
        self.assertAlmostEqual(fraction(raoult(.25, .6)), .12)

    def test_vapor_pressure_interpolation(self):
        points = [(300-273.15, 100), (360-273.15, 400)]
        mid = 2/(1/300 + 1/360) - 273.15
        self.assertAlmostEqual(log_pressure(mid, *points), 200)
        self.assertAlmostEqual(log_pressure(mid, *reversed(points)), 200)
        with self.assertRaises(ValueError):
            log_pressure(10, *points)

    @unittest.skipUnless(find_spec("CoolProp"), "CoolProp required for saturation pressure")
    def test_ethanol(self):
        self.assertAlmostEqual(vapor_pressure("Ethanol", 60)/133.322, 350.5, delta=.5)


class TestAbsorption(unittest.TestCase):
    def test_regenerated_solvent(self):
        # Solvent loading rises by 0.08 at 1.5 times the minimum flow.
        line = OperatingLine.from_excess(.075, .80, .125, 1.5, .005)
        self.assertAlmostEqual(line.y_top, .015)
        self.assertAlmostEqual(line.x_bottom, .085)
        self.assertAlmostEqual(line.slope, .75)
        self.assertAlmostEqual(line.liquid(line.gas(.04)), .04)
        self.assertAlmostEqual(line.gas(line.x_bottom), .075)

    def test_three_integrals(self):
        line = OperatingLine(.08, .01, 0, .04)
        closed = line.ntu(1)
        self.assertAlmostEqual(closed, .07*log(4)/.03)
        self.assertAlmostEqual(closed, line.tabulated_ntu([(0, 0), (.02, .02), (.06, .06)]))
        self.assertAlmostEqual(closed, line.midpoint_ntu(lambda x: x, 5000), places=6)

    def test_nonlinear_equilibrium(self):
        eq = [(x, .55*x + 5*x*x) for x in (0, .003, .008, .015, .022, .03)]
        line = OperatingLine(.042, .006, 0, .024)
        numeric = line.midpoint_ntu(lambda x: interpolate(x, eq), 10000)
        self.assertAlmostEqual(line.tabulated_ntu(eq), numeric, places=5)
        with self.assertRaises(ValueError):
            line.tabulated_ntu(eq[:4])

    def test_parallel_lines(self):
        line = OperatingLine(5, 1, 0, 2)
        self.assertAlmostEqual(line.ntu(2), 4)
        self.assertAlmostEqual(line.stages(2), 4)
        self.assertAlmostEqual(line.staircase(2)[-1][1], 5)

    def test_equilibrium_steps(self):
        # For A=2 and Y_top=1, complete steps give Y=3,7,15.
        line = OperatingLine(15, 1, 0, 7)
        self.assertAlmostEqual(line.stages(1), 3)
        self.assertEqual(line.staircase(1)[::2], [(0, 1), (1, 3), (3, 7), (7, 15)])
        for factor in [.95, 1.17, 1.5]:
            line = OperatingLine(10, 1, 0, 9/factor)
            nt = line.stages(1)
            self.assertAlmostEqual(line.ntu(1), nt*log(factor)/(1-1/factor))
            path = line.staircase(1)
            self.assertLess(path[-3][1], 10)
            self.assertGreaterEqual(path[-1][1], 10)

    def test_pinch(self):
        line = OperatingLine(.1, .01, 0, .1)
        with self.assertRaises(ValueError):
            line.ntu(1)
        with self.assertRaises(ValueError):
            line.stages(1)
        with self.assertRaises(ValueError):
            line.tabulated_ntu([(0, 0), (.05, .06), (.1, .07)])
        with self.assertRaises(ValueError):
            line.midpoint_ntu(lambda x: x)

    def test_column_dimensions(self):
        self.assertAlmostEqual(ideal_diameter(pi, 1), 2)
        self.assertAlmostEqual(htu(1, .1, 2, 10, .5), 1)
        # Round after applying the efficiency to the fractional stage count.
        line = OperatingLine(4.25, 1, 0, 3.25)
        theoretical = line.stages(1)
        self.assertAlmostEqual(theoretical, 3.25)
        self.assertEqual(tray_section(theoretical, .70, .5), (5, 2))
        self.assertEqual(tray_section(ceil(theoretical), .70, .5), (6, 2.5))


class TestTransport(unittest.TestCase):
    def test_diffusion(self):
        # At 324 K, the square root of T is 18. The two molar volumes are perfect cubes.
        pressure = 2 * KGF_CM2_TO_PA
        d = gas_diffusivity(50.85, pressure, 20, 80, 27, 64)
        self.assertAlmostEqual(d * 1e6, .43 * 18**3 * .25 / (2 * 49))
        reverse = gas_diffusivity(50.85, pressure, 80, 20, 64, 27)
        self.assertAlmostEqual(reverse / d, 1)
        self.assertAlmostEqual(scale_diffusivity(d, 50.85, pressure*2, 50.85, pressure) / d, .5)

    def test_resistances(self):
        self.assertAlmostEqual(overall_gas(2, 4, 2), 1)
        self.assertAlmostEqual(overall_gas(2, 4, 2)/3, overall_gas(2/3, 4, 6))

    def test_gas_film(self):
        # Choose Sc = 1 to isolate the Reynolds exponent.
        packing = (80, 1.25, 1.25e-5, 1e-5, .034)
        film = gas_film(.25, *packing)
        self.assertAlmostEqual(film.re, 1000)
        self.assertAlmostEqual(film.sc, 1)
        self.assertAlmostEqual(film.beta * .034 / 1e-5, .407 * 1000**.655)
        self.assertAlmostEqual(gas_film(.5, *packing).beta / film.beta, 2**.655)

    def test_gas_film_limits(self):
        packing = (80, 1.25, 1.25e-5, 1e-5, .034)
        for flux, expected_re in [(.0025, 10), (2.5, 10000)]:
            self.assertAlmostEqual(gas_film(flux, *packing).re, expected_re)
        for flux in (.00249, 2.501):
            with self.assertRaises(ValueError):
                gas_film(flux, *packing)

    def test_liquid_film_units(self):
        rho, mu, diffusivity = 1000, .0015, 1.5e-9
        speed, area, wetting = .006, 125, .8
        params = (area, wetting, rho, mu, diffusivity)
        film = liquid_film(speed*rho, *params)
        self.assertAlmostEqual(film.re, 160)
        self.assertAlmostEqual(film.sc, 1000)
        self.assertAlmostEqual(film.length**3 * GRAVITY / (mu/rho)**2, 1)
        self.assertAlmostEqual(film.beta * film.length / diffusivity, .0021 * 160**.75 * 1000**.5)
        self.assertAlmostEqual(liquid_htu(film), speed / (area * wetting * film.beta))
        faster = liquid_film(16*speed*rho, *params)
        self.assertAlmostEqual(liquid_htu(faster) / liquid_htu(film), 2)


if __name__ == "__main__":
    unittest.main()
