"""Acceptance checks for the Model A storage experiment and its raw outputs."""

import csv
import json
import math
from pathlib import Path
import subprocess
import unittest

import matplotlib
from PIL import Image

from experiments.task3.cavity import HBARC_EV_M, MASS_PHI_EV, SETS, outgoing_mode, shape_factor, step_modes
from experiments.task3.conversion import magnetic_slab, reciprocal_cycle
from experiments.task3.dynamics import pair_rate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results/task3'
FIGURES = ROOT/'results/figures/task3'


class Task3Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads((RESULTS/'summary.json').read_text(encoding='utf-8'))

    def rows(self, name):
        with (RESULTS/name).open(encoding='utf-8', newline='') as handle:
            return list(csv.DictReader(handle))

    def test_cavity_modes_outgoing_pole_and_shape(self):
        self.assertEqual(step_modes(1.5, 1.), [])
        self.assertGreater(len(step_modes(1.5, 1., 'slab')), 0)
        self.assertAlmostEqual(shape_factor(1), 0., places=12)
        self.assertTrue(all(shape_factor(ell) > 0 for ell in range(2, 20)))
        ratio, _ = outgoing_mode(10., 11., 1.)
        self.assertAlmostEqual(ratio, 1., places=6)
        rows = self.rows('shape_energy.csv')
        for row in rows:
            if abs(float(row['displacement'])) > 1e-10:
                self.assertGreater(float(row['monopole_delta_ev']), 0)
                self.assertGreater(float(row['quadrupole_delta_ev']), 0)
        self.assertLess(self.summary['shape']['relative_quadrupole_error'], 5e-4)
        self.assertLess(self.summary['shape']['shape_basis_difference'], 1e-8)
        for state in self.rows('cavity_scan.csv'):
            self.assertLess(float(state['omega_ev']), float(state['wall_mass_ev']))
            self.assertLessEqual(float(state['rho_over_cutoff']), .1)
            self.assertGreater(float(state['monopole_soft_ev3']), 0)

    def test_charge_energy_and_discretization_convergence(self):
        checks = self.summary['time_checks']
        self.assertLess(max(check['charge_error'] for check in checks), 1e-12)
        self.assertLess(checks[-1]['energy_error'], 1e-5)
        self.assertLess(checks[1]['energy_error']/checks[0]['energy_error'], .3)
        self.assertLess(checks[3]['energy_error']/checks[2]['energy_error'], .3)
        self.assertLess(abs(checks[3]['scalar_energy_ratio']-checks[0]['scalar_energy_ratio']), .004)
        errors = self.summary['mode_discretization_relative_errors']
        self.assertTrue(all(fine < .3*coarse for coarse, fine in zip(errors, errors[1:])))
        self.assertLess(errors[-1], 1e-5)
        bvp = self.summary['radial_bvp']
        self.assertTrue(bvp['converged'])
        self.assertLess(bvp['rms_residual'], 2e-5)
        self.assertLess(bvp['boundary_residual'], 1e-8)
        self.assertLess(bvp['central_density_over_sat'], 1e-8)
        self.assertLess(bvp['peak_density_over_cutoff'], .1)
        self.assertLess(self.summary['bvp_relative_omega_difference'], 1e-5)
        outgoing = self.summary['smooth_outgoing']
        self.assertGreater(outgoing['tau_s'], 1.)
        self.assertLess(outgoing['phase_match_residual'], 1e-8)
        self.assertLess(outgoing['width_relative_integration_difference'], 1e-5)
        history = self.rows('evolution.csv')
        self.assertAlmostEqual(float(history[-1]['time_m_phi']), 24.)
        self.assertLess(max(abs(float(row['charge_error'])) for row in history), 1e-12)

    def test_pair_threshold_and_driven_dynamics(self):
        radius = 1e-4/HBARC_EV_M
        self.assertEqual(pair_rate(SETS['A'], radius, 2*MASS_PHI_EV), 0.)
        self.assertEqual(pair_rate(SETS['A'], radius, 1.99*MASS_PHI_EV, distorted=True), 0.)
        width = pair_rate(SETS['A'], radius, 8*MASS_PHI_EV, distorted=True)
        fine = pair_rate(SETS['A'], radius, 8*MASS_PHI_EV, distorted=True, nodes=140)
        self.assertGreater(width, 0.)
        self.assertAlmostEqual(fine/width, 1., places=8)
        res = self.summary['floquet_at_resonance']
        self.assertLess(res['0.02'], 0.)
        self.assertGreater(res['0.08'], 0.)
        for measured, expected in self.summary['difference_drive'].values():
            self.assertAlmostEqual(measured/expected, 1., places=4)

    def test_converter_reciprocity_and_passive_cycle_limit(self):
        forward, reverse, flux_error = magnetic_slab(2., 10., 8.107870515998862)
        self.assertAlmostEqual(forward, .5, places=7)
        self.assertAlmostEqual(forward, reverse, places=12)
        self.assertLess(flux_error, 1e-12)
        self.assertLess(self.summary['max_converter_flux_residual'], 1e-12)
        lifetime = 1/math.log1p(2/86400.)
        optimum = reciprocal_cycle(1., 1., lifetime, 1., 1.)['roundtrip_efficiency']
        self.assertTrue(7e-11 < optimum < 8e-11)
        self.assertLessEqual(self.summary['best_matched_roundtrip'], optimum)

    def test_output_integrity_and_report(self):
        from experiments.task3.run_task3 import save_figure
        import matplotlib.pyplot as plt

        self.assertGreaterEqual(len(self.rows('cavity_scan.csv')), 100)
        self.assertEqual(len(self.rows('pair_rates.csv')), 36)
        for name in ('shape_energy.csv', 'floquet.csv', 'radial_profile.csv', 'evolution.csv'):
            self.assertTrue(self.rows(name), name)
        self.assertEqual(self.summary['glyph_warnings'], 0)
        self.assertIn('Backend Agg', (RESULTS/'environment.txt').read_text(encoding='utf-8'))
        self.assertEqual(matplotlib.get_backend().lower(), 'agg')
        for name in ('leakage_and_cycle.png', 'stability_and_profiles.png',
                     'pair_emission_and_floquet.png', 'coupled_time_evolution.png'):
            path = FIGURES/name
            with Image.open(path) as image:
                self.assertEqual(image.format, 'PNG')
                self.assertGreater(image.width, 500)
                self.assertGreater(image.height, 350)
                image.verify()
        fig = plt.figure()
        try:
            fig.text(.1, .1, '한글')
            with self.assertRaises((ValueError, UserWarning)):
                save_figure(fig, 'invalid_label.png')
        finally:
            plt.close(fig)
        report = (ROOT/'research/notes/task3-energy-storage-and-conversion.md').read_text(encoding='utf-8')
        self.assertNotRegex(report, r'\b(TODO|TBD)\b')
        for heading in ('해석적 증명', '수치 검증', '근사적 추정', '결정 불가'):
            self.assertIn(heading, report)

    def test_task1_task2_baselines_match_head(self):
        paths = ['experiments/*.py', 'experiments/task1/', 'experiments/task2/',
                 'research/README.md', 'research/roadmap.md', 'research/notes/*.md',
                 'results/*.json', 'results/task1/', 'results/task2/',
                 'results/figures/task1/', 'results/figures/task2/',
                 'tests/test_common_integrity.py', 'tests/test_task1_acceptance.py',
                 'tests/test_task2_acceptance.py',
                 ':(exclude)research/notes/task3-energy-storage-and-conversion.md',
                 ':(exclude)experiments/task3/', ':(exclude)results/task3/']
        status = subprocess.check_output(['git', 'status', '-uall', '--porcelain', '--', *paths],
                                         cwd=ROOT, text=True)
        self.assertEqual(status.strip(), '')
