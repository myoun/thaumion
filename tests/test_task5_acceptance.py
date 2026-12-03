"""Acceptance checks for the Task 5 scientific artifacts and solver limits."""

import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from experiments.task5.collisions_and_vortices import Grid, residuals
from experiments.task5.finite_temperature import Liquid
from experiments.task5.relativistic_tov import eft_cap, integrate_star, weak_gravity_error
from experiments.task5.run_task5 import representative_sets

ROOT = Path(__file__).resolve().parents[1]


class TestTask5Physics(unittest.TestCase):
    def test_nonuniform_gp_charge_energy_and_time_convergence(self):
        grid = Grid(2, 48, 24)
        x, y = grid.xy
        psi = np.exp(-((x - 0.8) ** 2 + (y + 0.2) ** 2) / 9) * np.exp(0.12j * x)
        history, coarse = grid.evolve(psi, 0.8, 0.025, grid.diagnostics)
        middle_history, middle = grid.evolve(psi, 0.8, 0.0125, grid.diagnostics)
        _, fine = grid.evolve(psi, 0.8, 0.00625, grid.diagnostics)
        capped, _ = grid.evolve(psi, 0.1, 0.1, grid.diagnostics)
        self.assertLess(capped[0]["time_step"] * float(np.max(grid.k_sq)), np.pi)
        drift = residuals(history)
        self.assertLess(drift["norm_max_rel_drift"], 1e-11)
        self.assertLess(drift["energy_max_rel_drift"], 5e-3)
        self.assertLess(residuals(middle_history)["energy_max_rel_drift"], drift["energy_max_rel_drift"])
        self.assertGreater(np.linalg.norm(coarse - fine) / np.linalg.norm(middle - fine), 3.5)

    def test_thermal_recovers_cold_branch_and_matches_gas(self):
        for name, params in representative_sets().items():
            with self.subTest(name=name):
                liquid = Liquid(params)
                cold = liquid.state(1, 0)
                self.assertAlmostEqual(cold["pressure"] / (liquid.binding * liquid.n_sat), 0, places=12)
                low = liquid.state(1, liquid.binding / 1000)
                self.assertLess(abs(low["mu_shift"] - cold["mu_shift"]) / liquid.binding, 1e-6)
                warm = liquid.coexistence(liquid.binding)
                self.assertLess(warm["mu_shift"], 0)
                self.assertGreater(warm["n_vapor"], 0)
                self.assertLess(warm["n_vapor"], 0.1 * warm["n"])
                self.assertLess(abs(warm["pressure"] - warm["p_vapor"]) / (liquid.binding * liquid.n_sat), 1e-9)
                self.assertLess(warm["f_thermal"], 0)

    def test_tov_newton_limit_and_eft_cutoffs(self):
        sets = representative_sets()
        for name in ("A", "D"):
            with self.subTest(name=name):
                self.assertLess(weak_gravity_error(sets[name].xi), 5e-5)
        params = sets["D"]
        star = integrate_star(2.0, params.xi, 0.01)
        tight = eft_cap(star, params, 0.1)
        loose = eft_cap(star, params, 1.0)
        self.assertFalse(tight["peak_in_cutoff"])
        self.assertTrue(loose["peak_in_cutoff"])
        self.assertAlmostEqual(tight["star"]["x_center"], 1.0)
        self.assertIs(loose["star"], star)


class TestTask5Artifacts(unittest.TestCase):
    def test_summary_has_conservation_refinement_and_cutoff_results(self):
        summary = json.loads((ROOT / "results/task5/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["glyph_warning_count"], 0)
        dynamics = summary["dynamics"]
        self.assertLess(dynamics["collision_max_norm_drift"], 1e-10)
        self.assertLess(dynamics["collision_max_energy_drift"], 0.08)
        for record in dynamics["collision_halving"].values():
            steps = record["time_steps"]
            self.assertEqual(steps["coarse"], steps["space_only"])
            self.assertEqual(steps["time_only"], steps["both"])
            self.assertAlmostEqual(2 * steps["both"] / steps["coarse"], 1, delta=0.002)
            self.assertLess(record["both"]["norm_max_rel_drift"], 1e-10)
            self.assertLess(record["end_core_norm_differences"]["both"], 0.30)
        for record in dynamics["vortices"].values():
            self.assertLess(record["fine"]["norm_max_rel_drift"], 1e-10)
            self.assertLess(record["fine"]["energy_max_rel_drift"], 0.08)
            self.assertLess(record["profile_refinement_error"], 5e-4)
        for name, record in summary["tov"].items():
            with self.subTest(name=name):
                self.assertLess(record["step_halving_rel_error"]["mass"], 1e-4)
                self.assertLess(record["step_halving_rel_error"]["radius"], 1e-4)
                self.assertLess(record["max_cs2_on_scan"], 1)
                for cut in record["eft"]:
                    self.assertEqual(cut["peak_in_cutoff"], record["peak"]["rho_over_lambda2"] <= cut["cutoff"])
                    self.assertLessEqual(cut["star"]["rho_over_lambda2"], cut["cutoff"] * (1 + 1e-12))
                    self.assertLessEqual(cut["star"]["mass_kg"], record["peak"]["mass_kg"] * (1 + 1e-8))

    def test_png_integrity_english_labels_and_report_hygiene(self):
        figures = sorted((ROOT / "results/figures/task5").glob("*.png"))
        self.assertEqual(len(figures), 4)
        for figure in figures:
            with self.subTest(figure=figure.name), Image.open(figure) as image:
                self.assertEqual(image.format, "PNG")
                self.assertGreater(image.width, 500)
                labels = image.info["Description"]
                self.assertTrue(labels.isascii())
                self.assertRegex(labels, r"[A-Za-z]+")
                image.verify()
        self.assertGreaterEqual(len(list((ROOT / "results/task5").glob("*.csv"))), 3)
        report = (ROOT / "research/notes/task5-collective-dynamics-and-extreme-matter.md").read_text(encoding="utf-8")
        self.assertNotRegex(report, r"\b(?:TODO|TBD)\b|\ufffd")
        self.assertRegex(report, r"[가-힣]")
        for section in ("해석적 유도", "수치 검증", "근사적 추정", "결정 불가"):
            self.assertIn(section, report)


if __name__ == "__main__":
    unittest.main()
