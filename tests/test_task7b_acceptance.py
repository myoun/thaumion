import csv
import importlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
runner = importlib.import_module("task7b_phase_separation")


class Task7BAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = ROOT / "results/task7b"
        cls.summary = json.loads((cls.directory / "summary.json").read_text())

    def test_protected_inputs_and_set_e(self):
        self.assertEqual(runner.fingerprint_inputs(), self.summary["prior_artifacts_sha256"])
        self.assertEqual(self.summary["sets"]["E"]["status"], "preliminary_unadopted")
        self.assertEqual(self.summary["interface"]["by_set"]["E"]["status"], "preliminary_unadopted")
        self.assertFalse(self.summary["interface"]["by_set"]["D"]["NR_valid"])

    def test_artifacts(self):
        index = self.summary["figures"]
        self.assertEqual(len(index), 4)
        self.assertEqual(self.summary["glyph_warning_count"], 0)
        for name in index:
            self.assertFalse(Path(name).is_absolute())
            self.assertEqual((ROOT / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        with (self.directory / "phase_diagram.csv").open() as f:
            rows = list(csv.DictReader(f))
        n = sum(map(len, self.summary["droplets"].values()))
        n += sum(len(v) for k,v in self.summary["kg_extensions"].items() if k.startswith("finite_"))
        self.assertEqual(len(rows), n + len(self.summary["gp_finite_sponge"]))
        self.assertTrue({r["outcome"] for r in rows} <= set("ABCU"))
        self.assertTrue((self.directory / "environment.txt").is_file())
        self.assertTrue(runner.REPORT.is_file())

    def test_linear_modes_and_wall(self):
        self.assertLess(max(x["fit_fractional_error"] for x in self.summary["linear_gp"]), .02)
        rows = self.summary["linear_kg_floquet"]
        self.assertEqual(len(rows), 18)
        self.assertLess(max(x["determinant_error"] for x in rows), 5e-9)
        vals = {r["density_ratio"]:r["low_charge"]["gamma_per_Mt"] for r in rows if r["xi"]==100}
        self.assertEqual(vals[.6], 0)
        self.assertGreater(vals[.7], 0)
        ref = self.summary["interface"]["by_set"]["A"]["sigma_ratio_to_task1"]
        self.assertGreater(ref, 1)

    def test_grid_coverage(self):
        from itertools import product
        for eng in ("GP", "KG"):
            pool = self.summary["periodic"][eng]
            xi_values = (100,) if eng == "GP" else (100, 10, .5)
            expected = set(product(xi_values, (1,2), (.5,.6,.7,.85,1.,1.2), (1,2)))
            got = {(r["xi"],r["dimension"],r["density_ratio"],r["ratio"]) for r in pool}
            self.assertEqual(got, expected)
            pool = self.summary["droplets"][eng]
            expected = set(product((1,2), (.6,.8,1.,1.3,1.6), (5,15,40)))
            got = {(r["dimension"],r["density_ratio"],r["radius_ratio"]) for r in pool}
            self.assertEqual(got, expected)

    def test_kg_charge_and_censoring(self):
        for r in self.summary["periodic"]["KG"] + self.summary["droplets"]["KG"]:
            self.assertLess(r["max_charge_error"], 1e-8)
            self.assertGreaterEqual(r["max_energy_error"], 0)
            if r["tau_sep"] is not None:
                self.assertLessEqual(r["tau_sep"], r["t_end"])
            if not r["hard_4to2_shell_with_20pct_nyquist_margin"]:
                self.assertIsNone(r["high_k_energy_final"])
        for rows in self.summary["portal_comparison"].values():
            for r in rows:
                if r["censoring"] != "observed":
                    self.assertIsNone(r["tau_sep_s"])
                    self.assertIsNone(r["tau_sep_over_tau_mathieu"])

    def test_x_and_t_convergence_audited(self):
        self.assertTrue(self.summary["convergence"]["GP"])
        results = self.summary["convergence"]["KG"]
        self.assertTrue(any(r["passed"] for r in results))
        for r in results:
            self.assertEqual(r["space"]["N"], 2*r["base"]["N"])
            self.assertAlmostEqual(2*r["time"]["dt"]/r["base"]["dt"], 1., delta=.002)


if __name__ == "__main__":
    unittest.main()
