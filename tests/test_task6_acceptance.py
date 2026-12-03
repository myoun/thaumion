"""Physics, legacy regressions, and Task 6 artifact acceptance."""

import csv
import hashlib
import json
import math
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from experiments.task6 import atomic_molecular_recheck as atom
from experiments.task6 import constraints_and_optics as optics
from experiments.task6 import matter_mana_forces as forces
from experiments.task6 import run_task6 as run


class TestTask6Serialization(unittest.TestCase):
    def test_nested_numpy_scalars_preserve_json_types(self):
        summary = {'values': [np.bool_(True), np.bool_(False), np.int64(7), np.float32(1.25)]}
        values = json.loads(run.encode_summary(summary))['values']
        self.assertEqual(values, [True, False, 7, 1.25])
        self.assertEqual([type(value) for value in values], [bool, bool, int, float])

    def test_nonfinite_numpy_float_is_rejected(self):
        with self.assertRaises(ValueError):
            run.encode_summary({'value': np.float32(np.nan)})


class TestTask6Physics(unittest.TestCase):
    def test_zero_background_recovers_existing_results(self):
        matter, conversion, _, task2 = (run.load_reference(name) for name in run.INPUTS)
        bounds, binding = atom.zero_field_baseline()
        errors = run.baseline_checks(bounds, binding, matter, conversion, task2)
        self.assertLess(errors['Hardy_abs'], 1e-12)
        self.assertLess(errors['H_1s_Hartree'], 1e-11)
        self.assertLess(errors['H2_zero_T_eV'], 1e-9)
        self.assertLess(errors['conversion_static_max_abs_eV'], 1e-9)
        self.assertLess(errors['task2_vacuum_abs_probability'], 1e-10)
        self.assertLess(errors['task2_blocking_threshold_abs_eV2'], 1e-18)

    def test_uniform_e_and_nonuniform_static_limits(self):
        self.assertEqual(atom.uniform_e_instability(4.0, 2.0), (0.0, 0.0))
        self.assertEqual(atom.uniform_e_instability(1.0, -2.0), (math.sqrt(3), 0.75))
        with self.assertRaises(ValueError):
            atom.uniform_e_instability(0.0, 2.0)
        bounds, binding = atom.zero_field_baseline()
        base = atom.evaluate(0, 100, bounds, binding)
        screened = atom.evaluate(1e-8, 100, bounds, binding)
        near = atom.evaluate(-atom.MASS ** 2 * (1 - 1e-10), 100, bounds, binding)
        marginal = atom.evaluate(-atom.MASS ** 2, 100, bounds, binding)
        below = atom.evaluate(-2 * atom.MASS ** 2, 100, bounds, binding)
        self.assertGreater(screened['uniform_E_crit_V_m'], base['uniform_E_crit_V_m'])
        self.assertLess(screened['pair_exact_upper_eV'], base['pair_exact_upper_eV'])
        self.assertEqual(near['hardy_g_me_upper'], base['hardy_g_me_upper'])
        self.assertGreater(near['H2_neutral_margin_lower_eV'], 3.18)
        massless_limit = atom.matter.ALPHA * abs(atom.COUPLING) * 100 * atom.TESLA_EV2 / 2
        self.assertLessEqual(near['pair_exact_upper_eV'], massless_limit)
        self.assertLess(abs(near['pair_exact_upper_eV'] / massless_limit - 1), 1e-5)
        self.assertEqual(marginal['status'], 'marginal')
        self.assertAlmostEqual(below['vacuum_growth_eV'], atom.MASS)
        self.assertNotIn('H2_neutral_margin_lower_eV', below)

    def test_classical_force_normalization_and_sign(self):
        self.assertEqual(forces.portal_potential_force(0.5, 2, 2, 3), (0.25, -0.75))
        self.assertEqual(forces.portal_potential_force(-0.5, 2, 2, 3), (-0.25, 0.75))
        self.assertEqual(forces.classical_mode(1, 2, 1, 2, 0, 1, 1)['F_N'], 0.0)
        results = run.numerical_checks()
        self.assertLess(max(results.values()), 1e-5)

    def test_scattering_dimensions_recoil_and_void_channel(self):
        coefficient, mass, energy = 1e-6, 10.0, 1e-4
        sigma = forces.photon_cross_section(coefficient, mass, energy)
        expected = coefficient ** 2 * energy ** 4 * atom.HBARC ** 2 / (12 * math.pi * mass ** 2)
        self.assertLess(abs(sigma / expected - 1), 7e-5)
        self.assertAlmostEqual(forces.photon_cross_section(coefficient, mass, 2 * energy) / sigma, 16, places=2)
        self.assertEqual(forces.photon_cross_section(0, mass, energy), 0)
        for medium in forces.MEDIA:
            a = forces.stopping_row(medium, 1e-8, 1, 10, atom.MASS)
            b = forces.stopping_row(medium, -1e-8, 1, 10, atom.MASS)
            self.assertEqual(a['C_eV_inv2'], -b['C_eV_inv2'])
            self.assertGreater(a['matter_sigma_born_upper_m2'], 0)
            self.assertEqual(a['stopping_upper_eV_m'], b['stopping_upper_eV_m'])
            self.assertAlmostEqual(a['inverse_mfp_upper_m_inv'] * a['mfp_lower_m'], 1)
            self.assertEqual(a['stopping_upper_eV_m'], a['inverse_mfp_upper_m_inv'] * a['recoil_max_eV'])
            self.assertLess(a['born_strength'], 1e-4)

    def test_optics_weak_field_and_opaque_limit(self):
        task2 = run.load_reference('task2/summary.json')
        media = {data['key']: data for data in task2['six_media_benchmark_2eV_10T']}
        air = optics.optics_row(media['air'], 0, atom.COUPLING, 10, 2)
        earth = optics.optics_row(media['air'], 0, atom.COUPLING, 5e-5, 2)
        self.assertAlmostEqual(air['phase_rad'] / earth['phase_rad'] * (5e-6) ** 2, 1)
        self.assertGreater(air['phase_rad'], 1e-6)
        self.assertLess(air['lossless_forward_conversion_envelope'], 1e-7)
        copper = optics.optics_row(media['conductor'], 0, atom.COUPLING, 10, 2)
        self.assertTrue(copper['ordinary_opaque_for_path'])
        self.assertIsNone(copper['lossless_forward_conversion_envelope'])


class TestTask6Deliverables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = run.load_reference('task6/summary.json')

    def test_constraint_layers_and_input_provenance(self):
        fictional = self.summary['fictional_matter_constraints']
        real = self.summary['real_world_comparisons']
        self.assertNotIn('references', fictional)
        self.assertNotIn('mana_sets', real)
        self.assertEqual({entry['set'] for entry in fictional['mana_sets']}, set('ABCD'))
        self.assertTrue(all(entry['causal_sat_branch'] for entry in fictional['mana_sets']))
        self.assertTrue(all('tree_DM_sigma_over_mass_cm2_g' not in entry for entry in fictional['mana_sets']))
        self.assertGreater(real['benchmark_to_CAST_ratio'], 1e8)
        self.assertEqual(set(real['references']), set(optics.REAL))
        original = run.load_reference('task2/summary.json')
        self.assertEqual(self.summary['task2_reused']['conservation'], original['conservation_verification'])
        self.assertEqual(self.summary['task2_reused']['benchmark'], {
            data['key']: data['T_gamma_phi'] for data in original['six_media_benchmark_2eV_10T'][:6]})
        for name, digest in self.summary['input_sha256'].items():
            self.assertEqual(digest, hashlib.sha256((run.ROOT / 'results' / name).read_bytes()).hexdigest())

    def test_csv_and_png_integrity(self):
        self.assertGreaterEqual(len(self.summary['csv_rows']), 3)
        for filename, count in self.summary['csv_rows'].items():
            with (run.RESULTS / filename).open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), count)
            self.assertTrue(rows)
            self.assertNotIn(None, rows[0])
        self.assertIn('backend=Agg', (run.RESULTS / 'environment.txt').read_text(encoding='utf-8'))
        self.assertEqual(self.summary['verification']['png_glyph_warnings'], 0)
        self.assertIn(len(self.summary['png_files']), (3, 4))
        for filename in self.summary['png_files']:
            path = run.FIGURES / filename
            with Image.open(path) as img:
                self.assertEqual(img.format, 'PNG')
                self.assertGreater(img.width, 500)
                self.assertGreater(img.height, 300)
                self.assertTrue(img.info['Description'].isascii())
                self.assertIn(' | ', img.info['Description'])
                img.verify()

    def test_research_report_hygiene(self):
        path = Path(run.ROOT, 'research/notes/task6-standard-physics-compatibility.md')
        report = path.read_text(encoding='utf-8')
        self.assertNotRegex(report, r'\b(?:TODO|TBD)\b')
        for section in ('해석적 증명', '수치 검증', '근사적 추정', '결정 불가', '가상 우주', '현실 실험'):
            self.assertIn(section, report)
        self.assertIn('nphys4109', report)
