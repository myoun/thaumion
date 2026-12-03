"""Acceptance tests for Task 7A (mixed matter/antimatter EFT matching, 4->2 channels, CW audit)."""

import json
import math
from pathlib import Path
import subprocess
import unittest

import numpy as np
from PIL import Image

from experiments import task7a_mixed_eft_matching as mod

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "task7a" / "summary.json"
REPORT = ROOT / "reports" / "task7a-mixed-eft-matching.md"
FIGURES = ROOT / "results" / "figures" / "task7a"


def load_summary():
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


class TestTask7aItem1(unittest.TestCase):
    def test_detailed_balance_and_scattering_lengths_live(self):
        sets = mod.load_sets()
        result = mod.audit_two_to_two(sets)
        self.assertLess(result["detailed_balance_max_rel_error"], 1e-12)
        self.assertLess(result["scattering_length_sigma_pp_rel_error"], 1e-10)
        self.assertLess(result["scattering_length_sigma_pm_rel_error"], 1e-10)
        self.assertAlmostEqual(result["task5_mismatch"]["sigma_ratio_correct_over_task5"], 4.0, places=12)

    def test_summary_records_task5_mismatch_and_channels(self):
        data = load_summary()["item1"]
        self.assertEqual(data["task5_mismatch"]["a_ratio_correct_over_task5"], 2.0)
        self.assertEqual(data["task5_mismatch"]["sigma_ratio_correct_over_task5"], 4.0)
        self.assertEqual(len(data["amplitudes_tree"]), 5)
        decomposition = data["o2_decomposition_psi_psibar"]
        self.assertAlmostEqual(decomposition["s_channel"], decomposition["t_channel"], places=14)
        self.assertAlmostEqual(decomposition["u_channel"], 0.0, places=14)
        self.assertLess(data["detailed_balance_max_rel_error"], 1e-12)


class TestTask7aItem2(unittest.TestCase):
    def test_exact_lie_normal_form(self):
        info = mod.assert_normal_form()
        self.assertEqual(info["second_order_quartic_per_lam4_sq"]["(2, 1)"], "-15/64")
        self.assertEqual(info["second_order_quartic_per_lam4_sq"]["(3, 0)"], "-1/32")

    def test_richardson_coefficients_in_summary(self):
        data = load_summary()["item2"]
        self.assertLess(data["max_rel_error_K"]["quad"], 1e-6)
        self.assertLess(data["max_rel_error_K"]["hb"], 1e-6)
        for key in ("xi_100", "xi_10"):
            rows = data["richardson"][key]["rows"]
            self.assertEqual([r["ratio"] for r in rows], ["inf", "1", "2", "5"])
            self.assertLess(rows[0]["rel_error_K_exact_EOS"], 1e-6)
            for row in rows[1:]:
                self.assertLess(row["rel_error_K_quad"], 1e-6)
                self.assertLess(row["rel_error_K_hb"], 1e-6)
            self.assertLess(rows[1]["rel_error_b_mix_quad"], 1e-6)
            self.assertLess(rows[1]["rel_error_b_mix_hb"], 1e-6)

    def test_live_harmonic_balance_vs_quadrature_and_hamilton_relation(self):
        model = mod.Model(1.0, 0.1, 1.0)
        sol = model.harmonic_balance(0.04, 0.02, kmax=3)
        self.assertLess(sol["residual"], 1e-13)
        self.assertAlmostEqual(sol["I_a"], 0.04, places=13)
        self.assertAlmostEqual(sol["I_b"], 0.02, places=13)
        exact = model.E_mixed(0.04, 0.02) - 0.06
        self.assertLess(abs(sol["excess"] / exact - 1), 1e-8)
        h = 1e-4
        d_plus = (model.E_mixed(0.04 + h, 0.02) - model.E_mixed(0.04 - h, 0.02)) / (2 * h)
        self.assertLess(abs(sol["omega_a"] - d_plus), 1e-7)

    def test_equal_mixture_is_real_odd_harmonic_series(self):
        model = mod.Model(1.0, 0.1, 1.0)
        sol = model.harmonic_balance(0.03, 0.03, kmax=2)
        self.assertAlmostEqual(sol["omega_a"], sol["omega_b"], places=12)
        ks = list(sol["ks"])
        for k, c in zip(ks, sol["c"]):
            self.assertAlmostEqual(c, sol["c"][ks.index(-k - 1)], places=12)

    def test_set_d_nr_breakdown_and_negative_result(self):
        data = load_summary()["item2"]
        coeffs = data["set_d_nr_coefficients"]
        self.assertAlmostEqual(coeffs["xi"], 0.5, places=12)
        self.assertLess(coeffs["b_eff_over_b0"], 0)
        self.assertLess(coeffs["B_over_b0"], 0)
        point = [p for p in data["set_d_collapse"] if p["xi"] == 0.5][0]
        self.assertFalse(point["nr_saturation_exists"])
        self.assertTrue(point["exact_pure_sat_exists"])
        for p in data["exact_phase_points"]:
            if p["xi"] >= 100:
                self.assertLess(abs(p["n_cross_exact"] / p["n_crit_nr"] - 1), 0.01)

    def test_adiabatic_invariance_improves_with_slower_ramp(self):
        ramps = load_summary()["item2"]["adiabatic_invariance"]
        errs = [r["relative_error_vs_energy_change"] for r in ramps]
        self.assertGreater(errs[0], errs[1])
        self.assertGreater(errs[1], errs[2])
        self.assertLess(errs[2], 1e-5)

    def test_integrators_agree_with_harmonic_balance(self):
        data = load_summary()["item2"]
        for key in ("integrator_cross_check_asymmetric", "integrator_cross_check_equal"):
            self.assertLess(data[key]["dop853_max_rel_dev_from_hb"], 1e-9)
            self.assertLess(data[key]["yoshida4_max_rel_dev_from_hb"], 1e-6)


class TestTask7aItem3(unittest.TestCase):
    def test_exchange_sums_and_ratio_scaling(self):
        sum_a, terms_a = mod.four_to_two_exchange_sum("psi_psi_psibar_psibar_to_psi_psibar")
        sum_b, _ = mod.four_to_two_exchange_sum("psi_psi_psi_psibar_to_psi_psi")
        self.assertEqual(len(terms_a), 9)
        self.assertAlmostEqual(sum_a, -0.75, places=12)
        self.assertAlmostEqual(sum_b, -1.125, places=12)
        per_set = load_summary()["item3"]["per_set"]
        for label, entry in per_set.items():
            ratio = entry["rates"]["channels_4to2"]["psi_psi_psibar_psibar_to_psi_psibar"]["exchange_over_contact_times_xi"]
            self.assertAlmostEqual(ratio, -0.25, places=10)

    def test_set_e_is_preliminary_and_derived_values(self):
        data = load_summary()
        self.assertEqual(data["set_E_status"], "preliminary_unadopted")
        set_e = data["sets"]["E"]
        self.assertEqual(set_e["status"], "preliminary_unadopted")
        self.assertAlmostEqual(set_e["xi"], 100.0, places=9)
        self.assertAlmostEqual(set_e["rho_sat"] / 7.5e7, 1.0, places=12)
        self.assertAlmostEqual(data["item3"]["per_set"]["E"]["cw"]["z"] / 7.5e8, 1.0, places=12)
        self.assertEqual(data["item3"]["per_set"]["E"]["status"], "preliminary_unadopted")

    def test_cw_audit_covers_all_sets_and_is_perturbative(self):
        per_set = load_summary()["item3"]["per_set"]
        self.assertEqual(sorted(per_set), ["A", "B", "C", "D", "E"])
        for label in "CE":
            self.assertGreater(per_set[label]["cw"]["z"], 1.0)
        for label, entry in per_set.items():
            cw = entry["cw"]
            self.assertLess(cw["V_CW_over_u_bind"], 1e-6, label)
            self.assertLess(abs(cw["drho_over_rho"]), 1e-6, label)
            if "direct_vs_first_order_rel" in cw:
                self.assertLess(cw["direct_vs_first_order_rel"], 1e-3)
        sets = mod.load_sets()
        live = mod.cw_audit(sets["B"])
        self.assertAlmostEqual(live["drho_over_rho"] / per_set["B"]["cw"]["drho_over_rho"], 1.0, places=10)

    def test_cw_shape_function_matches_series_and_closed_form(self):
        z = 0.5
        series = mod.phi_loop_series(z, 0)
        closed = (1 + z) ** 2 * math.log1p(z) - z - 1.5 * z * z
        self.assertLess(abs(series / closed - 1), 1e-12)
        self.assertLess(abs(mod.phi_loop_g(1e-3) / (1e-9 / 3) - 1), 1e-3)


class TestTask7aArtifacts(unittest.TestCase):
    def test_summary_has_no_absolute_paths(self):
        text = SUMMARY.read_text(encoding="utf-8")
        self.assertNotIn("C:/", text)
        self.assertNotIn("C:" + chr(92), text)
        self.assertNotIn("Users", text)
        json.loads(text)

    def test_figures_are_valid_pngs_with_no_glyph_warnings(self):
        data = load_summary()
        self.assertEqual(data["figures"]["glyph_warning_count"], 0)
        self.assertGreaterEqual(len(mod.FIGURE_NAMES), 3)
        for name in mod.FIGURE_NAMES:
            path = FIGURES / name
            self.assertTrue(path.exists(), name)
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                pixels = np.asarray(image.convert("L"))
            self.assertGreater(width, 1000)
            self.assertGreater(height, 400)
            self.assertGreater(float(pixels.std()), 5.0)

    def test_figure_labels_are_english_ascii(self):
        source = Path(mod.__file__).read_text(encoding="utf-8")
        self.assertTrue(source.isascii())
        self.assertFalse(any(0xAC00 <= ord(ch) <= 0xD7A3 for ch in source))

    def test_environment_and_csv_exist(self):
        env = (ROOT / "results" / "task7a" / "environment.txt").read_text(encoding="utf-8")
        for token in ("python==", "numpy==", "scipy==", "matplotlib=="):
            self.assertIn(token, env)
        self.assertTrue((ROOT / "results" / "task7a" / "set_audit.csv").exists())

    def test_report_hygiene(self):
        text = REPORT.read_text(encoding="utf-8")
        for banned in ("TODO", "TBD", "FIXME"):
            self.assertNotIn(banned, text)
        for required in ("preliminary_unadopted", "finite_temperature.py", "Set D", "Coleman", "Richardson"):
            self.assertIn(required, text)
        self.assertNotIn("C:" + chr(92), text)
        self.assertNotIn("C:/", text)


class TestTask7aRepositoryIntegrity(unittest.TestCase):
    PROTECTED = ("experiments/", "research/", "results/task1/", "results/task2/", "results/task3/", "results/task4/",
                 "results/task5/", "results/task6/", "tests/")

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()

    def test_existing_files_unmodified(self):
        changed = set(self.git("diff", "--name-only", "HEAD")) | set(self.git("ls-files", "-d"))
        touched = [p for p in changed if p.startswith(self.PROTECTED)]
        self.assertEqual(touched, [])

    def test_forbidden_files_absent(self):
        for rel in ("AGENTS.md", "GEMINI.md", "experiments/__init__.py"):
            self.assertFalse((ROOT / rel).exists(), rel)

    def test_task1_sets_read_only_values(self):
        sets = mod.load_sets()
        self.assertEqual(sorted(sets), ["A", "B", "C", "D", "E"])
        self.assertAlmostEqual(sets["D"]["xi"], 0.5, places=12)
        self.assertEqual(sets["A"]["status"], "adopted_task1")


if __name__ == "__main__":
    unittest.main()
