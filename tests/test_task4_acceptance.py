"""Task 4 analytical benchmarks and generated-artifact checks."""

import csv
import json
import math
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
from scipy.optimize import brentq

from experiments.task4.dynamics import linear_benchmark
from experiments.task4.physics import (
    BODIES, C, G_NEWTON, HBARC_EV_M, SETS, capture_scales, exact_modes,
    exact_relativistic_eos, gpp_frequency_squared, hydrostatic_profile,
    instabilities, morphology, saturation_properties,
)
from experiments.task4.transport import ENVIRONMENTS, exact_center_fraction, solve_depletion

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'task4'


class Task4Acceptance(unittest.TestCase):
    def test_exact_dispersion_determinant_and_limits(self):
        for parameter_set in SETS:
            sat = saturation_properties(parameter_set)
            for ratio in (0.3, 0.8, 1.2):
                e = exact_relativistic_eos(sat['rho_sat_ev2']*ratio, parameter_set.mass_ev,
                                           parameter_set.lam4_phys, parameter_set.c6_ev_m2)
                mu = float(e['mu_rel'])
                a = float(e['rho']*e['d2V_drho2'])
                for k in (1e-5*mu, 0.1*mu, mu):
                    for w_sq in exact_modes(k, mu, a):
                        left = (k*k-w_sq)*(k*k+2*a-w_sq)
                        right = 4*mu*mu*w_sq
                        self.assertAlmostEqual(left/mu**4, right/mu**4, places=12)
                k = 1e-6*mu
                self.assertAlmostEqual(float(exact_modes(k, mu, a)[0])/k**2, float(e['cs2']), places=11)
            peak = instabilities(parameter_set, 'Spinodal', 0.3, 1e7)
            self.assertGreater(peak['spin_rate_s_inv'], 0)
            self.assertLess(peak['gravity_to_spin_squared_rate'], 1e-20)
        for k in (0., 1e-8):
            grav = gpp_frequency_squared(k, 1, 1, 0.01)
            ungrav = gpp_frequency_squared(k, 1, 1, 0.01, gravity=False)
            self.assertAlmostEqual(float(ungrav-grav)/(4*math.pi*G_NEWTON*0.01), 1, places=12)

    def test_hydrostatic_redshift_and_capture(self):
        for parameter_set in SETS:
            sat = saturation_properties(parameter_set)
            for body in BODIES:
                with self.subTest(set=parameter_set.name, body=body.name):
                    relative = np.array([0., 1., 1.02, 2., 1e8])
                    radii = relative * body.radius_m
                    dense, tracer, degeneracy = hydrostatic_profile(parameter_set, body, radii)
                    self.assertGreater(dense[0], dense[1])
                    self.assertAlmostEqual(dense[2]/sat['n_sat_m3'], 1, places=12)
                    self.assertEqual(dense[3], 0)
                    self.assertTrue(np.all(np.diff(tracer) < 0))
                    self.assertLess(degeneracy[0], 0.01)
                    mu_inf = sat['mu_sat_ev']*math.sqrt(1+2*body.potential(radii[2])/C**2)
                    target_mu = mu_inf/math.sqrt(1+2*body.potential(0)/C**2)
                    def residual(ratio):
                        e = exact_relativistic_eos(ratio*sat['rho_sat_ev2'], parameter_set.mass_ev,
                                                   parameter_set.lam4_phys, parameter_set.c6_ev_m2)
                        return float(e['mu_rel'])/target_mu - 1
                    rho_ratio = brentq(residual, 0.95, 1.1, xtol=1e-14)
                    expected = 2*target_mu*rho_ratio*sat['rho_sat_ev2']/HBARC_EV_M**3
                    self.assertAlmostEqual(dense[0]/expected, 1, places=10)
                    capture = capture_scales(body)
                    self.assertAlmostEqual(capture['focus_cross_section_factor'] * capture['minimum_fractional_energy_loss'], 1)
                    self.assertGreater(capture['momentum_loss_sigma_m2'], 0)
            filament = morphology(parameter_set)
            self.assertGreater(filament['fastest_wavelength_m'], filament['cutoff_wavelength_m'])
            self.assertGreater(filament['breakup_efold_s'], 0)

    def test_thermal_tracer_recovers_relativistic_limit(self):
        sun = BODIES[-1]
        radii = np.array([0, sun.radius_m, np.inf])
        _, tracer, occupancy = hydrostatic_profile(SETS[1], sun, radii)
        expected = (1 + 2*sun.potential(radii)/C**2)**-1.5
        np.testing.assert_allclose(tracer/tracer[-1], expected, rtol=5e-13, atol=0)
        self.assertLess(float(occupancy.max()), 0.01)

    def test_time_domain_dispersion_and_diffusive_balance(self):
        coarse = linear_benchmark(dt=1/16)
        fine = linear_benchmark(dt=1/64)
        self.assertLess(fine['relative_error'], 0.003)
        self.assertLess(fine['relative_error'], coarse['relative_error'])
        self.assertLess(fine['norm'], 1e-10)
        errors = []
        for grid in (8, 16, 32):
            sink, history = solve_depletion(ENVIRONMENTS[0], 4, grid)
            errors.append(abs(sink['min_steady_fraction']-exact_center_fraction(4)))
            self.assertLess(sink['charge_balance_error'], 1e-8)
            self.assertGreater(sink['t90_s'], 0)
            self.assertAlmostEqual(history[-1]['mean_fraction'], 1, places=3)
        self.assertLess(errors[2], errors[1])
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[2], 0.001)

    def test_artifacts_convergence_and_report(self):
        summary = json.loads((DATA/'summary.json').read_text(encoding='utf-8'))
        self.assertIn('agg', summary['versions']['backend'].lower())
        self.assertEqual(summary['glyph_warnings'], 0)
        self.assertLess(summary['conservation']['norm'], 1e-10)
        self.assertLess(summary['conservation']['energy'], 0.02)
        self.assertLess(summary['convergence']['time_fine'], summary['convergence']['time_coarse'])
        self.assertLess(summary['convergence']['spatial_fine'], summary['convergence']['spatial_coarse'])
        self.assertGreaterEqual(len(summary['table_rows']), 3)
        self.assertIn('python=', (DATA/'environment.txt').read_text(encoding='utf-8'))
        for item, count in summary['table_rows'].items():
            with (DATA/f'{item}.csv').open(encoding='utf-8', newline='') as handle:
                self.assertEqual(sum(1 for _ in csv.DictReader(handle)), count)
        self.assertIn(len(summary['figures']), (3, 4))
        for name in summary['figures']:
            path = ROOT/'results'/'figures'/'task4'/f'{name}.png'
            with Image.open(path) as image:
                self.assertEqual(image.format, 'PNG')
                self.assertEqual(image.info['Language'], 'en')
                self.assertTrue(image.info['Title'].isascii())
                image.verify()
            with Image.open(path) as image:
                self.assertTrue(any(low < high for low, high in image.convert('RGB').getextrema()))
        report = (ROOT/'research'/'notes'/'task4-natural-accumulation-and-distribution.md').read_text(encoding='utf-8')
        for term in ('해석적 증명', '수치 검증', '근사적 추정', '결정 불가', '유입', '재충전'):
            self.assertIn(term, report)
        self.assertNotRegex(report, r'\b(?:TODO|TBD)\b')


if __name__ == '__main__':
    unittest.main()
