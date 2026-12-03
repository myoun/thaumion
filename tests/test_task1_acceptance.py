"""Black-box acceptance and physics verification tests for Task 1 (Model A matter & storage)."""

import importlib
import json
import math
from pathlib import Path
import unittest

import numpy as np

from tests import REPO_ROOT, ensure_repo_paths

ensure_repo_paths()

RESULTS_DIR = REPO_ROOT / "results"
TASK1_RESULTS_DIR = RESULTS_DIR / "task1"
TASK1_SUMMARY_PATH = TASK1_RESULTS_DIR / "summary.json"


def _flatten_text(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).lower()


def _find_numeric_values(obj, key_substrings):
    """Collect numeric values whose dict key contains any of key_substrings."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and any(sub in kl for sub in key_substrings):
                found.append((k, float(v)))
            found.extend(_find_numeric_values(v, key_substrings))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_find_numeric_values(item, key_substrings))
    return found


def _rel_eos(rho, mass, lam4, c6):
    rho = np.asarray(rho, dtype=float)
    v_rel = (mass ** 2) * rho - 0.5 * lam4 * (rho ** 2) + (c6 / 3.0) * (rho ** 3)
    dv = (mass ** 2) - lam4 * rho + c6 * (rho ** 2)
    d2v = -lam4 + 2.0 * c6 * rho
    mu_rel = np.sqrt(np.maximum(0.0, dv))
    n = 2.0 * mu_rel * rho
    u_rel = dv * rho + v_rel
    p = dv * rho - v_rel
    cs2 = (rho * d2v) / (2.0 * dv + rho * d2v)
    return {
        "V_rel": v_rel,
        "dV": dv,
        "d2V": d2v,
        "mu_rel": mu_rel,
        "n": n,
        "u_rel": u_rel,
        "P": p,
        "cs2": cs2,
    }


class TestTask1BaselineCrossChecks(unittest.TestCase):
    def test_exact_relativistic_eos_identities_and_baseline_eft_json(self):
        eft_json = json.loads((RESULTS_DIR / "model-a-eft-viability.json").read_text(encoding="utf-8"))
        self.assertIn("parameter_mapping", eft_json)
        self.assertLess(eft_json["verification_metrics"]["b_eff_richardson_rel_error"], 1e-8)
        self.assertLess(eft_json["verification_metrics"]["max_cs2_fd_vs_analytic_rel_error"], 1e-7)

        # Verify thermodynamic identities across xi in [0.2, 1e3] and rho >= rho_sat
        mass = 2.5
        lam4 = 0.05
        for xi in (0.20, 0.25, 1.0, 10.0, 100.0):
            c6 = xi * (lam4 ** 2) / (mass ** 2)
            rho_sat = 0.75 * lam4 / c6
            rho_grid = rho_sat * np.geomspace(1.0, 20.0, 40)
            eos = _rel_eos(rho_grid, mass, lam4, c6)

            # Identity: u_rel - P = 2 * V_rel
            np.testing.assert_allclose(eos["u_rel"] - eos["P"], 2.0 * eos["V_rel"], rtol=1e-13, atol=1e-15)

            # Saturation properties: P(rho_sat) == 0, cs2(rho_sat) == 3/(16*xi)
            self.assertAlmostEqual(float(eos["P"][0]) / float(eos["u_rel"][0]), 0.0, places=13)
            self.assertAlmostEqual(float(eos["cs2"][0]), 3.0 / (16.0 * xi), places=12)

            # Causality & thermodynamic stability: 0 < cs2 < 1 for xi > 3/16, rho >= rho_sat
            self.assertTrue(np.all(eos["cs2"] > 0.0))
            self.assertTrue(np.all(eos["cs2"] < 1.0))

            # Finite-difference dP/du == cs2 and bulk modulus K = n dP/dn = (u + P) cs2
            drho = rho_sat * 1e-5
            eos_p = _rel_eos(rho_grid[1:] + drho, mass, lam4, c6)
            eos_m = _rel_eos(rho_grid[1:] - drho, mass, lam4, c6)
            dp_du_fd = (eos_p["P"] - eos_m["P"]) / (eos_p["u_rel"] - eos_m["u_rel"])
            np.testing.assert_allclose(dp_du_fd, eos["cs2"][1:], rtol=1e-8)

            dp_dn_fd = (eos_p["P"] - eos_m["P"]) / (eos_p["n"] - eos_m["n"])
            k_from_n = eos["n"][1:] * dp_dn_fd
            k_analytic = (eos["u_rel"][1:] + eos["P"][1:]) * eos["cs2"][1:]
            np.testing.assert_allclose(k_from_n, k_analytic, rtol=1e-8)

            # Asymptotic speed of sound cs2(rho -> inf) -> 1/2
            eos_asymp = _rel_eos(rho_sat * 1e6, mass, lam4, c6)
            self.assertAlmostEqual(float(eos_asymp["cs2"]), 0.5, places=5)

            # Binding energy per particle |e_bind|/M = 1 - sqrt(1 - 3/(16*xi))
            ebind_over_m = 1.0 - float(eos["mu_rel"][0]) / mass
            self.assertAlmostEqual(ebind_over_m, 1.0 - math.sqrt(1.0 - 3.0 / (16.0 * xi)), places=13)

    def test_baseline_quantum_d_and_model_selection_discrepancy_reference(self):
        qd_json = json.loads((RESULTS_DIR / "mana-quantum-d-check.json").read_text(encoding="utf-8"))
        self.assertFalse(qd_json["verdict"]["single_component_pure_LHY_D"])
        self.assertTrue(qd_json["verdict"]["model_A_remains_cleanest_single_component_fallback"])
        self.assertLess(abs(qd_json["single_component_1loop"]["attractive_real_total"]), 1e-14)

        ms_json = json.loads((RESULTS_DIR / "mana-model-selection.json").read_text(encoding="utf-8"))
        # Exact analytical root for P_max = 0.9 at B = 10 T, omega = 2.0 eV
        # P_max = (gB)^2 / ((gB)^2 + (m_eff^2/(2*omega))^2) = 0.9 => m_eff^2 = 2*omega*gB/3
        conv_json = json.loads((RESULTS_DIR / "conversion-scales.json").read_text(encoding="utf-8"))
        g_ev_inv = conv_json["model"]["g_eV_inverse"]
        b_ev2 = 10.0 * 195.3527756477759  # exact 10 T in eV^2 from conversion_scales
        m_eff2_exact = (2.0 * 2.0 * g_ev_inv * b_ev2) / 3.0
        delta_m2_exact = m_eff2_exact - (1e-5) ** 2
        grid_delta_m2 = ms_json["key_results"]["exp009_compatibility"]["delta_m2_90pct_cutoff_eV2"]
        # Prior discrete 200-pt grid gave ~5.111e-8 vs exact ~5.087e-8 (<1% discretization offset)
        self.assertGreater(grid_delta_m2, delta_m2_exact)
        self.assertLess(abs(grid_delta_m2 - delta_m2_exact) / delta_m2_exact, 0.01)


class TestTask1ModulesAndDeliverables(unittest.TestCase):
    def test_task1_modules_import_cleanly(self):
        for mod_name in (
            "experiments.task1",
            "experiments.task1.model_a_physics",
            "experiments.task1.parameter_scan",
            "experiments.task1.droplet_and_eos",
            "experiments.task1.energy_storage",
            "experiments.task1.run_task1",
        ):
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)

    def test_task1_summary_schema_and_all_requirements(self):
        self.assertTrue(TASK1_SUMMARY_PATH.is_file(), f"Missing {TASK1_SUMMARY_PATH}")
        summary = json.loads(TASK1_SUMMARY_PATH.read_text(encoding="utf-8"))
        text = _flatten_text(summary)

        # R1.1 Parameter scan, constraints, condition classification, contact 3 scales, SI & R3 separation
        for keyword in (
            "xi",
            "lambda",
            "kappa",
            "necessary",
            "sufficient",
            "convergence",
            "contact",
            "naturalness",
            "unitarity",
            "relativistic",
            "nr",
            "si",
        ):
            self.assertTrue(
                keyword in text or keyword.replace("relativistic", "rel") in text,
                f"Task 1 summary missing R1.1 coverage token '{keyword}'",
            )

        # R1.1: check grid convergence shift < 1% (0.01) if reported numerically
        conv_vals = _find_numeric_values(summary, ["grid_convergence", "refinement_shift", "convergence_shift", "convergence_rel"])
        if conv_vals:
            for k, val in conv_vals:
                if "shift" in k.lower() or "diff" in k.lower() or "err" in k.lower():
                    self.assertLess(abs(val), 0.01, f"Parameter scan grid shift {k}={val} exceeds 1%")

        # R1.2: EOS, surface tension, 3D droplet virial < 1e-3, gravitational scale, b_tilde=0.2 note, finite-T static bounds
        for keyword in (
            "bulk_modulus",
            "cs2_sat",
            "sigma_surf",
            "healing_length",
            "virial",
            "grav",
            "evap",
            "superfluid",
            "b_tilde",
        ):
            self.assertIn(keyword, text, f"Task 1 summary missing R1.2 concept '{keyword}'")

        virial_vals = _find_numeric_values(summary, ["virial_residual", "virial_err", "virial_rel"])
        self.assertGreaterEqual(len(virial_vals), 1, "Task 1 summary must report 3D droplet virial residual")
        for k, val in virial_vals:
            if "3d" in k.lower() or "droplet" in k.lower() or "virial" in k.lower():
                self.assertLess(abs(val), 1e-3, f"3D droplet virial residual {k}={val} >= 1e-3")

        # R1.3: U(1) Noether charge conservation (< 1e-10 norm drift), 5 storage mechanisms, decay channels
        for keyword in ("u1_conservation", "compression", "breathing", "surface", "metastable"):
            self.assertIn(keyword, text, f"Task 1 summary missing R1.3 concept '{keyword}'")

        norm_drifts = _find_numeric_values(summary, ["norm_drift", "charge_drift", "u1_drift", "noether_drift"])
        self.assertGreaterEqual(len(norm_drifts), 1, "Task 1 summary must report U(1) charge/norm drift")
        for k, val in norm_drifts:
            self.assertLess(abs(val), 1e-10, f"U(1) norm drift {k}={val} >= 1e-10")

        # R1.4: Quantitative storage evaluation, theoretical vs accessible, battery/fuel/nuclear benchmarks, indeterminable lifetime
        for keyword in (
            "theor",
            "accessibility",
            "reversible",
            "li_ion",
            "hydrocarbon",
            "fission",
            "indeterminable",
        ):
            alt = keyword.replace("_", "")
            self.assertTrue(
                keyword in text or alt in text or keyword.replace("li_ion", "li-ion") in text,
                f"Task 1 summary missing R1.4 concept '{keyword}'",
            )

    def test_task1_r3_non_exclusion_of_em_suppressed_mana(self):
        """R3: Dense mana EM-suppression (delta_m^2 >= 5.09e-8 eV^2) is diagnostic only, not excluded."""
        summary = json.loads(TASK1_SUMMARY_PATH.read_text(encoding="utf-8"))
        text = _flatten_text(summary)
        self.assertTrue(
            "diagnostic" in text or "em_transparent" in text or "em_suppressed" in text or "suppression" in text,
            "Task 1 summary must separate EM conversion boundary as a diagnostic classification per R3.",
        )

    def test_task1_csv_outputs_non_empty(self):
        csvs = list(TASK1_RESULTS_DIR.glob("*.csv"))
        self.assertGreaterEqual(len(csvs), 2, "Expected multiple CSV tables in results/task1/")
        for csv_path in csvs:
            lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(lines), 3, f"CSV too short: {csv_path}")

    def test_task1_environment_recorded(self):
        env_path = TASK1_RESULTS_DIR / "environment.txt"
        self.assertTrue(env_path.is_file(), "Missing results/task1/environment.txt")
        env_text = env_path.read_text(encoding="utf-8")
        self.assertIn("3.13", env_text)
        self.assertIn("numpy", env_text.lower())

    def test_task1_direct_physics_and_eos_interface(self):
        from experiments.task1 import droplet_and_eos, model_a_physics, parameter_scan

        # 1. Baseline cross-checks via Task 1 module
        bc = model_a_physics.cross_check_baselines()
        self.assertLess(bc["b2_natural_to_SI_rel_err"], 1e-8)
        self.assertLess(bc["reference_xi100_checks"]["baseline_eft_json_b_eff_err"], 1e-8)
        self.assertLess(abs(bc["baseline_discrepancies_and_caveats"]["quantum_d_1loop_att_re_total"]), 1e-14)
        self.assertLess(bc["baseline_discrepancies_and_caveats"]["em_90pct_cutoff_rel_diff"], 0.01)

        # 2. Exact relativistic EOS identities via Task 1 implementation
        eos_chk = droplet_and_eos.verify_eos_thermodynamic_identities()
        self.assertLess(eos_chk["max_u_minus_P_identity_rel_err"], 1e-13)
        self.assertLess(eos_chk["max_cs2_fd_rel_err"], 1e-7)
        self.assertLess(eos_chk["max_bulk_modulus_fd_rel_err"], 1e-7)

        # 3. Representative sets vs R3 non-exclusion of EM-suppressed dense mana
        summary = json.loads(TASK1_SUMMARY_PATH.read_text(encoding="utf-8"))
        rep_sets = summary["r1_1_parameter_scan"]["representative_sets"]
        self.assertGreaterEqual(len(rep_sets), 3)
        has_em_suppressed = False
        has_em_transparent = False
        for rs in rep_sets:
            pm = rs["params"]
            p = model_a_physics.ModelAParams(
                mass_ev=pm["M_eV"],
                lam4_phys=pm["lam4_phys"],
                lambda_cutoff_ev=pm["Lambda_eV"],
                lam6=pm["lam6"],
                kappa=pm["kappa"],
                name=rs["name"],
            )
            sat = model_a_physics.saturation_properties(p)
            chk = parameter_scan.evaluate_point_constraints(p, droplet_radius_m=0.05)
            self.assertTrue(chk["core_valid"], f"{rs['name']} failed core_valid")
            self.assertAlmostEqual(sat["n_sat_m3"], rs["saturation"]["n_sat_m3"], delta=1e-6 * sat["n_sat_m3"])
            # Regression: exact R_grav_bulk_m formula sqrt(5 * c^2 * (|e_bind|/M) / (4*pi*G*rho_rest)) < R_grav_compress_m
            r_grav_expected = math.sqrt(
                (5.0 * sat["e_bind_over_M"] * (model_a_physics.LIGHT_SPEED ** 2))
                / (4.0 * math.pi * model_a_physics.G_NEWTON * sat["rho_mass_rest_kg_m3"])
            )
            self.assertLess(abs(sat["R_grav_bulk_m"] - r_grav_expected) / r_grav_expected, 1e-12)
            self.assertLess(sat["R_grav_bulk_m"], sat["R_grav_compress_m"])
            if sat["EM_transparent_90pct_10T"]:
                has_em_transparent = True
            else:
                has_em_suppressed = True
        self.assertTrue(has_em_transparent and has_em_suppressed)

        # Verify false vacuum (xi = 1/9 < 3/16) is rejected
        p_bad = model_a_physics.ModelAParams(mass_ev=1.0, lam4_phys=1.0, lambda_cutoff_ev=3.0, lam6=1.0, kappa=0.0)
        chk_bad = parameter_scan.evaluate_point_constraints(p_bad)
        self.assertFalse(chk_bad["vacuum_stable"])
        self.assertFalse(chk_bad["core_valid"])

        # Verify EM-suppressed dense mana point remains core_valid (R3 non-exclusion)
        p_dense = model_a_physics.ModelAParams(mass_ev=1e3, lam4_phys=1e-2, lambda_cutoff_ev=1e4, lam6=1.0, kappa=1e-6)
        chk_dense = parameter_scan.evaluate_point_constraints(p_dense)
        self.assertTrue(chk_dense["core_valid"])
        self.assertFalse(chk_dense["EM_transparent_90pct_10T"])

    def test_task1_direct_1d_interface_3d_droplet_and_u1_conservation(self):
        from experiments.task1 import droplet_and_eos, energy_storage

        # 1D planar interface BVP virial & psi-vs-chi normalization consistency
        iface = droplet_and_eos.solve_1d_planar_interface(xi=10.0, n_mesh=200)
        self.assertLess(iface["sigma_virial_rel_err"], 1e-8)
        self.assertLess(iface["sigma_analytic_rel_err"], 1e-7)
        self.assertLess(
            abs(iface["sigma_virial_psi"] - iface["sigma_virial_chi_norm"]) / iface["sigma_analytic"],
            1e-12,
        )

        # 3D NR GPP droplet virial residual < 1e-3
        sol3d = droplet_and_eos.solve_3d_gpp_droplet_nr(
            70.0, b_tilde=0.25, gamma_g=0.0, r_max=18.0, n_grid=300, r_init=1.8, dtau=0.012, max_steps=6000
        )
        self.assertTrue(sol3d["converged"])
        self.assertFalse(sol3d["evaporated"])
        self.assertLess(sol3d["virial_residual"], 1e-3)

        # 3D relativistic Q-ball single-point check (virial < 1e-3)
        qb_pt = droplet_and_eos._shoot_qball_scaled(0.05, xi=10.0, r_hat_max=40.0)
        self.assertLess(qb_pt["virial_residual"], 1e-3)

        # U(1) Noether charge conservation (norm drift < 1e-10, CN energy drift < 1e-5) & fixed-Q metastable audit
        u1 = energy_storage.verify_u1_conservation_and_breathing_mode()
        self.assertLess(u1["max_u1_norm_drift"], 1e-10)
        self.assertLess(u1["max_energy_drift"], 1e-5)
        self.assertGreater(u1["omega_breath_dimless"], 0.0)

        meta = energy_storage.analyze_metastable_phase_fixed_q()
        for row in meta["fixed_Q_metastable_audit"]:
            self.assertTrue(row["unique_minimum_of_u_over_n"])

        # Verify all 5 storage mechanisms & 4 conventional benchmarks in summary
        summary = json.loads(TASK1_SUMMARY_PATH.read_text(encoding="utf-8"))
        st_eval = summary["r1_3_r1_4_energy_storage"]["storage_evaluation"]
        self.assertEqual(len(st_eval["mechanisms_evaluation"]), 5)
        self.assertGreaterEqual(len(st_eval["conventional_storage_benchmarks"]), 4)

    def test_task1_gate2_regressions_qball_vs_gpp_and_extreme_xi_interface(self):
        from experiments.task1 import droplet_and_eos, model_a_physics

        # 1. Cross-check 3D NR GPP (N_min, R_min) vs relativistic 3D Q-ball ODE (E_bind=0) at xi=100
        gpp = droplet_and_eos.verify_3d_gpp_branch_and_convergence()
        qb = droplet_and_eos.solve_qball_branch(xi=100.0)
        p = model_a_physics.ModelAParams(
            mass_ev=1.0,
            lam4_phys=0.05,
            lambda_cutoff_ev=1.0 / math.sqrt(100.0 * (0.05 ** 2)),
            lam6=1.0,
        )
        a_tree = p.a_tree_ev_m2
        b_eff = p.b_eff_ev_m5
        n_sat_nr = a_tree / (2.0 * b_eff)
        chi_star2 = n_sat_nr / 3.0
        l_star = math.sqrt(3.0 / (2.0 * p.mass_ev * a_tree * n_sat_nr))
        n_gpp = chi_star2 * (l_star ** 3) * gpp["N_min_dimless_b0p25"]
        r_gpp = gpp["near_min_sol"]["R_90"] * l_star * model_a_physics.HBARC_EV_M

        branch_sorted = sorted(qb["branch"], key=lambda row: row["omega_tilde"])
        crossings = [
            i for i in range(len(branch_sorted) - 1)
            if branch_sorted[i]["E_bind_tilde"] * branch_sorted[i + 1]["E_bind_tilde"] <= 0.0
        ]
        self.assertGreaterEqual(len(crossings), 1, "Q-ball branch at xi=100 must cross E_bind=0")
        idx = crossings[0]
        b0, b1 = branch_sorted[idx], branch_sorted[idx + 1]
        w = abs(b0["E_bind_tilde"]) / (abs(b0["E_bind_tilde"]) + abs(b1["E_bind_tilde"]))
        n_qb = (b0["Q_tilde"] * (1.0 - w) + b1["Q_tilde"] * w) / p.lam4_phys
        r_qb = (b0["R90_tilde"] * (1.0 - w) + b1["R90_tilde"] * w) * model_a_physics.HBARC_EV_M
        self.assertLess(abs(n_gpp - n_qb) / n_qb, 0.02)
        self.assertLess(abs(r_gpp - r_qb) / r_qb, 0.02)

        # 2. Extreme xi=1e4 1D planar interface BVP without cancellation
        iface_ext = droplet_and_eos.solve_1d_planar_interface(xi=10000.0, mass=1.0, lam4=0.05, n_mesh=400)
        self.assertLess(iface_ext["sigma_virial_rel_err"], 1e-8)
        self.assertLess(iface_ext["sigma_analytic_rel_err"], 1e-7)
        self.assertLess(iface_ext["profile_max_rel_err"], 1e-7)


if __name__ == "__main__":
    unittest.main()
