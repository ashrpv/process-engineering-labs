"""Material balances, limiting cases and independent checks of mass transfer."""

import unittest
from importlib.util import find_spec
from math import ceil, log, pi

from ..hydraulics.constants import STANDARD_PRESSURE_PA as ATM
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
        rho = additive_density([(900/78, 78, 900), (1200/123, 123, 1200)])
        self.assertAlmostEqual(rho, 1050)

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
        line = OperatingLine.from_excess(.04, .85, .2, 1.4, .0015)
        self.assertAlmostEqual(line.y_top, .006)
        self.assertAlmostEqual(line.slope, 1.4*(.04-.006)/(.2-.0015))
        self.assertAlmostEqual(line.liquid(line.gas(.04)), .04)
        self.assertAlmostEqual(line.gas(line.x_bottom), .04)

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
        line = OperatingLine.from_excess(.07, .90, .07/.615, 1.3)
        self.assertEqual(tray_section(line.stages(.615), .62, .6), (9, 4.8))
        n, h = tray_section(ceil(line.stages(.615)), .62, .6)
        self.assertEqual(n, 10)
        self.assertAlmostEqual(h, 5.4)


class TestTransport(unittest.TestCase):
    def test_diffusion(self):
        d = gas_diffusivity(100, ATM, 78, 92, 96, 118.2)
        self.assertAlmostEqual(d*1e6, 5.1324, places=4)
        self.assertAlmostEqual(d, gas_diffusivity(100, ATM, 92, 78, 118.2, 96))
        self.assertAlmostEqual(d, scale_diffusivity(2*d, 100, 2*ATM, ref_t=100))

    def test_resistances(self):
        self.assertAlmostEqual(overall_gas(2, 4, 2), 1)
        self.assertAlmostEqual(overall_gas(2, 4, 2)/3, overall_gas(2/3, 4, 6))

    def test_gas_film(self):
        result = gas_film(.95*.5, 50, .5, 13e-6, 16e-6, .05)
        self.assertAlmostEqual(result.beta, .0285, delta=.00005)
        with self.assertRaises(ValueError):
            gas_film(10, 50, .5, 13e-6, 16e-6, .05)

    def test_liquid_film_units(self):
        u, a, rho = 60/3600, 140*.86, 998
        film = liquid_film(u*rho, 140, .86, rho, .001, 1.8e-9)
        self.assertAlmostEqual(film.length*1e6, 46.78, delta=.01)
        self.assertAlmostEqual(film.beta*1e4, 2.173, delta=.001)
        self.assertAlmostEqual(liquid_htu(film), u/(a*film.beta))
        faster = liquid_film(16*u*rho, 140, .86, rho, .001, 1.8e-9)
        self.assertAlmostEqual(liquid_htu(faster)/liquid_htu(film), 2)


if __name__ == "__main__":
    unittest.main()
