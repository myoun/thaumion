"""Black-box acceptance and physics verification tests for Task 2 (In-medium EM-magic interaction)."""

import importlib
import json
import math
from pathlib import Path
import unittest

import numpy as np

from tests import REPO_ROOT, ensure_repo_paths

ensure_repo_paths()

RESULTS_DIR = REPO_ROOT / "results"
TASK2_RESULTS_DIR = RESULTS_DIR / "task2"
TASK2_SUMMARY_PATH = TASK2_RESULTS_DIR / "summary.json"


def _flatten_text(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).lower()


def _find_numeric_values(obj, key_substrings):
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


class TestTask2BaselineCrossChecks(unittest.TestCase):
    def test_unit_conversion_and_vacuum_reference_scales(self):
        conv_json = json.loads((RESULTS_DIR / "conversion-scales.json").read_text(encoding="utf-8"))
        ax_json = json.loads((RESULTS_DIR / "axion-em-first-study.json").read_text(encoding="utf-8"))
        self.assertTrue(conv_json["verification"]["unit_conversion_identity_checked"])
        self.assertLess(conv_json["verification"]["max_probability_error_vs_ODE"], 1e-11)
        self.assertAlmostEqual(ax_json["magnetic_conversion"]["max_em_fraction_of_initial_scalar_energy"], 0.9982825095, places=8)
        self.assertAlmostEqual(ax_json["traveling_packet"]["max_em_fraction"], 0.9382582847, places=8)

        # Verify exact 4-component transfer matrix in vacuum reproduces conversion-scales.json to < 1e-11
        hbarc = 197326980.4e-15  # eV * m
        ev_joule = 1.602176634e-19
        mu_zero = 1.25663706127e-6
        m_e = 510998.95069
        alpha = 7.2973525643e-3
        e_hl = math.sqrt(4.0 * math.pi * alpha)
        bohr_magneton = 5.7883817982e-5
        tesla_ev2 = 2.0 * m_e * bohr_magneton / e_hl
        density_ev4_to_si = ev_joule / (hbarc ** 3)
        self.assertLess(abs(density_ev4_to_si * (tesla_ev2 ** 2) - 1.0 / mu_zero) * mu_zero, 1e-8)

        omega = 2.0
        m_phi = 1e-5
        g = 1e-5 / m_e

        for key, b_tesla in (("1_T", 1.0), ("10_T", 10.0), ("100_T", 100.0)):
            ref = conv_json["key_conversion_scales"][key]
            l50 = ref["L_50_meters"]
            g_b = g * b_tesla * tesla_ev2

            # Exact coupled eigenmodes in natural units (eps=mu=1):
            # (omega^2 - k^2)(omega^2 - k^2 - m_phi^2) = omega^2 (gB)^2
            # Let D = omega^2 - k^2 => D(D - m_phi^2) = omega^2 (gB)^2
            disc = math.sqrt(m_phi ** 4 + 4.0 * (omega * g_b) ** 2)
            d_plus = 0.5 * (m_phi ** 2 + disc)
            d_minus = 0.5 * (m_phi ** 2 - disc)
            k_plus = math.sqrt(omega ** 2 - d_plus)
            k_minus = math.sqrt(omega ** 2 - d_minus)
            # Exact flux-normalized 2-mode projection in forward regime:
            # Mixing angle tan(2 theta) = 2 * omega * gB / m_phi^2
            sin2_2theta = (2.0 * omega * g_b) ** 2 / ((m_phi ** 2) ** 2 + (2.0 * omega * g_b) ** 2)
            # Rationalized difference avoids float64 subtractive cancellation in k_minus - k_plus
            delta_k_nat = disc / (k_plus + k_minus)
            p_exact = sin2_2theta * (math.sin(0.5 * delta_k_nat * l50 / hbarc) ** 2)

            # Paraxial limit matches conversion-scales.json to < 1e-12
            mismatch = (m_phi ** 2) / (2.0 * omega)
            wavenum_parax = math.sqrt(g_b ** 2 + mismatch ** 2)
            p_parax = sin2_2theta * (math.sin(0.5 * wavenum_parax * l50 / hbarc) ** 2)
            self.assertAlmostEqual(sin2_2theta, ref["max_conversion_fraction"], places=11)
            self.assertLess(abs(p_parax - 0.5), 1e-12)
            self.assertLess(abs(p_exact - 0.5), 1e-11)

    def test_coupled_dispersion_relation_with_mu_r_algebra(self):
        # Verify exact quadratic roots for k^2 in general complex dispersive medium with mu_r != 1:
        # [n_tilde^2 * omega^2 - k^2][omega^2 - k^2 - m_phi^2] = mu_r * omega^2 * (gB0)^2
        omega = 2.0
        m_phi = 1e-5
        eps_r = 2.1 + 0.03j
        mu_r = 1.4 + 0.01j
        n_sq = eps_r * mu_r
        gb = 5e-9

        a_sum = n_sq * (omega ** 2) + (omega ** 2 - m_phi ** 2)
        c_prod = n_sq * (omega ** 2) * (omega ** 2 - m_phi ** 2) - mu_r * (omega ** 2) * (gb ** 2)
        disc = np.sqrt(a_sum ** 2 - 4.0 * c_prod)
        k2_roots = [0.5 * (a_sum + disc), 0.5 * (a_sum - disc)]
        for k2 in k2_roots:
            lhs = (n_sq * (omega ** 2) - k2) * (omega ** 2 - k2 - m_phi ** 2)
            rhs = mu_r * (omega ** 2) * (gb ** 2)
            self.assertLess(abs(lhs - rhs), 1e-13)
            k_fwd = np.sqrt(k2)
            if k_fwd.imag < 0:
                k_fwd = -k_fwd
            self.assertGreaterEqual(k_fwd.imag, 0.0)


class TestTask2ModulesAndDeliverables(unittest.TestCase):
    def test_task2_modules_import_cleanly(self):
        for mod_name in (
            "experiments.task2",
            "experiments.task2.media_properties",
            "experiments.task2.coupled_medium_solver",
            "experiments.task2.boundaries_and_mana",
            "experiments.task2.run_task2",
        ):
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)

    def test_task2_summary_schema_six_media_and_physics_checks(self):
        self.assertTrue(TASK2_SUMMARY_PATH.is_file(), f"Missing {TASK2_SUMMARY_PATH}")
        summary = json.loads(TASK2_SUMMARY_PATH.read_text(encoding="utf-8"))
        text = _flatten_text(summary)

        # R2.2: All 6 required media present with dispersion, flux normalization, coherence length, B0 scan
        for medium in ("vacuum", "air", "water", "conductor", "plasma"):
            self.assertIn(medium, text, f"Task 2 summary missing medium '{medium}'")
        self.assertTrue(
            "dielectric" in text or "silica" in text or "sapphire" in text or "sio2" in text,
            "Task 2 summary missing general dielectric medium",
        )

        # R2.1: Dispersion, phase vs group velocity, flux normalization, energy & momentum conservation
        for concept in ("v_phase", "v_group", "energy_flux", "momentum", "brillouin"):
            self.assertIn(concept, text, f"Task 2 summary missing R2.1 concept '{concept}'")

        # Vacuum limit recovery < 1e-11
        vac_blk = summary.get("vacuum_baseline_check", {})
        self.assertTrue(vac_blk.get("passed", False), "vacuum_baseline_check.passed must be True")
        self.assertLess(abs(vac_blk["max_err_vs_conversion_json"]), 1e-11)
        self.assertLess(abs(vac_blk["max_err_vs_analytic"]), 1e-11)
        self.assertLess(abs(vac_blk["max_err_vs_2mode_ode"]), 1e-11)

        # Energy conservation R + T + A = 1 residual < 1e-10
        e_res = _find_numeric_values(summary, ["energy_residual", "energy_balance_err", "flux_conservation_err", "r_plus_t_plus_a_err"])
        self.assertGreaterEqual(len(e_res), 1, "Task 2 summary must report energy flux conservation residual")
        for k, val in e_res:
            self.assertLess(abs(val), 1e-10, f"Energy conservation residual {k}={val} >= 1e-10")

        # Momentum balance residual < 1e-8
        p_res = _find_numeric_values(summary, ["momentum_residual", "momentum_balance_err", "momentum_rel_err", "stress_balance_err"])
        self.assertGreaterEqual(len(p_res), 1, "Task 2 summary must report full momentum balance residual")
        for k, val in p_res:
            self.assertLess(abs(val), 1e-8, f"Momentum balance residual {k}={val} >= 1e-8")

        # R2.3: Boundaries, oblique Snell refraction, multilayer / inhomogeneous, penetration, waveguide
        for concept in ("qpm", "inhomogeneous", "waveguide", "penetration"):
            self.assertIn(concept, text, f"Task 2 summary missing R2.3 concept '{concept}'")
        oblique_csv = TASK2_RESULTS_DIR / "oblique_refraction.csv"
        self.assertTrue(oblique_csv.is_file(), "Missing results/task2/oblique_refraction.csv")
        oblique_text = oblique_csv.read_text(encoding="utf-8").lower()
        self.assertIn("theta2_gamma_deg", oblique_text)
        self.assertIn("tir_gamma", oblique_text)
        self.assertIn("surface_force_z_norm", oblique_text)

        # R2.4: Independent mana-background delta_m^2 effects (positive, negative/tachyonic, plasma resonance shift)
        for concept in ("delta_m", "tachyonic", "resonance", "trapping"):
            alt = concept.replace("_", "")
            self.assertTrue(
                concept in text or alt in text or "cutoff" in text,
                f"Task 2 summary missing R2.4 concept '{concept}'",
            )

    def test_task2_conductor_strong_damping_sanity(self):
        summary = json.loads(TASK2_SUMMARY_PATH.read_text(encoding="utf-8"))
        # Ensure all probabilities / reflectances / transmittances / absorptances are bounded in [0, 1]
        prob_vals = _find_numeric_values(summary, ["conversion_prob", "p_gamma_to_phi", "p_max", "reflectance", "transmittance", "absorptance"])
        for k, val in prob_vals:
            self.assertGreaterEqual(val, -1e-12, f"Negative probability/fraction {k}={val}")
            self.assertLessEqual(val, 1.0 + 1e-12, f"Unphysical >1 probability/fraction {k}={val}")

    def test_task2_csv_outputs_non_empty(self):
        csvs = list(TASK2_RESULTS_DIR.glob("*.csv"))
        self.assertGreaterEqual(len(csvs), 2, "Expected multiple CSV tables in results/task2/")
        for csv_path in csvs:
            lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(lines), 3, f"CSV too short: {csv_path}")

    def test_task2_environment_recorded(self):
        env_path = TASK2_RESULTS_DIR / "environment.txt"
        self.assertTrue(env_path.is_file(), "Missing results/task2/environment.txt")
        env_text = env_path.read_text(encoding="utf-8")
        self.assertIn("3.13", env_text)
        self.assertIn("numpy", env_text.lower())

    def test_task2_direct_vacuum_limit_and_unit_identities(self):
        import experiments.task2 as t2
        from experiments.task2 import coupled_medium_solver as cms

        unit_chk = t2.verify_unit_identities()
        self.assertLess(unit_chk["rel_err"], 1e-8)

        conv_json = json.loads((RESULTS_DIR / "conversion-scales.json").read_text(encoding="utf-8"))
        ax_json = json.loads((RESULTS_DIR / "axion-em-first-study.json").read_text(encoding="utf-8"))
        vac_chk = cms.verify_vacuum_baseline(conv_json, ax_json)
        self.assertTrue(vac_chk["passed"])
        self.assertLess(vac_chk["max_err_vs_analytic"], 1e-11)
        self.assertLess(vac_chk["max_err_vs_conversion_json"], 1e-11)
        self.assertLess(vac_chk["max_err_vs_2mode_ode"], 1e-11)
        self.assertLess(vac_chk["max_energy_flux_residual"], 1e-10)
        self.assertLess(vac_chk["max_momentum_z_residual"], 1e-8)

    def test_task2_direct_passivity_dispersion_mu_r_and_lagrangian_plus_g_sign(self):
        from experiments.task2 import coupled_medium_solver as cms
        from experiments.task2 import media_properties as mp

        media = mp.get_six_media()
        self.assertEqual(set(media.keys()), {"vacuum", "air", "water", "dielectric", "conductor", "plasma"})
        all_media = {**media, "silver": mp.make_conductor_silver()}

        # Verify passivity sign convention exp(-i*omega*t) across bands and v_phase != v_group in dispersive media
        for w_ev in (1e-4, 1e-2, 0.5, 2.0, 5.0, 10.0):
            for key, med in all_media.items():
                eps = med.eps_tilde(w_ev)
                mu = med.mu_tilde(w_ev)
                n_t = med.n_tilde(w_ev)
                self.assertGreaterEqual(eps.imag, 0.0, f"Non-passive Im(eps) in {key} at {w_ev} eV")
                self.assertGreaterEqual(mu.imag, 0.0, f"Non-passive Im(mu) in {key} at {w_ev} eV")
                self.assertGreaterEqual(n_t.imag, 0.0, f"Non-passive Im(n) in {key} at {w_ev} eV")
                self.assertGreaterEqual(n_t.real, 0.0, f"Negative Re(n) in {key} at {w_ev} eV")

        for key in ("water", "dielectric", "conductor"):
            derivs = all_media[key].dispersive_derivatives(2.0)
            self.assertNotAlmostEqual(derivs["v_phase_over_c"], derivs["v_group_over_c"], places=4)

        # Verify exact coupled dispersion with custom magnetic permeability mu_r != 1
        mag_med = mp.MediumModel(
            key="magnetic_test",
            name="Magnetic Test",
            selection_criterion="Synthetic magnetic medium for mu_r factor check",
            citation="Unit test",
            eps_fn=lambda w: np.full_like(w, 2.2 + 0.04j, dtype=np.complex128),
            mu_fn=lambda w: np.full_like(w, 2.5 + 0.05j, dtype=np.complex128),
        )
        disp = cms.solve_coupled_dispersion(mag_med, omega_ev=2.0, b_tesla=10.0)
        g_b = 1e-5 / 510998.95069 * 10.0 * 195.35277129480372
        for k_mode in (disp.k_plus_ev, disp.k_minus_ev):
            lhs = (disp.n_tilde**2 * (2.0**2) - k_mode**2) * ((2.0**2) - k_mode**2 - disp.m_phi_eff_sq_ev2)
            rhs = disp.mu_tilde * (2.0**2) * (g_b**2)
            self.assertLess(abs(lhs - rhs), 1e-12)
            self.assertGreaterEqual(k_mode.imag, 0.0)

        # Verify Lagrangian +g Ampere-Maxwell sign convention on 4x4 spatial matrix A (TE, kx=0):
        # curl H - d_t D = +g d_t phi B0  =>  d_z H_x = -i*omega*eps*E_y - i*omega*(g*B_0y)*phi => A[1, 2] = -1j*omega*gb
        # and (d_t^2 - d_z^2 + m_eff^2) phi = +g E.B0 => d_z^2 phi = (m_eff^2 - omega^2)*phi - g*B_0y*E_y => A[3, 0] = -gb
        A_te = cms._system_matrix_4x4(2.0, 1.0 + 0j, 1.0 + 0j, 1e-10, 1e-11, (0.0, 1e3, 0.0), 0.0, "TE")
        self.assertAlmostEqual(A_te[1, 2], -1j * 2.0 * 1e-8, places=16)
        self.assertAlmostEqual(A_te[3, 0], -1e-8, places=16)

        # Verify perpendicular polarization E_perp B0 decouples completely (B0 = B0_z z_hat at kx=0, TE E=E_y)
        vac = media["vacuum"]
        port = cms.LayerSpec(medium=vac, thickness_m=0.0, b_tesla=0.0)
        slab_z = cms.LayerSpec(medium=vac, thickness_m=8.107870515998862, b_vec_tesla=(0.0, 0.0, 10.0))
        res_dec = cms.solve_multilayer_scattering(port, [slab_z], port, omega_ev=2.0, kx_ev=0.0, polarization="TE")
        self.assertEqual(res_dec.T_gamma_phi, 0.0)
        self.assertEqual(res_dec.R_gamma_phi, 0.0)

    def test_task2_direct_six_media_conservation_and_conductor_bvp(self):
        from experiments.task2 import coupled_medium_solver as cms
        from experiments.task2 import media_properties as mp

        l_ref = 8.107870515998862
        media = mp.get_six_media(plasma_omega_p_ev=1e-5, plasma_nu_c_ev=1e-8)
        for key, med in media.items():
            res = cms.evaluate_medium_slab(med, l_ref, omega_ev=2.0, b_tesla=10.0, matched_ports=False)
            for frac in (res.R_gamma_gamma, res.R_gamma_phi, res.T_gamma_gamma, res.T_gamma_phi, res.absorbed_fraction):
                self.assertGreaterEqual(frac, -1e-12, f"Negative flux fraction in {key}")
                self.assertLessEqual(frac, 1.0 + 1e-12, f"Unphysical >1 flux fraction in {key}")
            flux_sum = res.R_gamma_gamma + res.R_gamma_phi + res.T_gamma_gamma + res.T_gamma_phi + res.absorbed_fraction
            self.assertLess(abs(flux_sum - 1.0), 1e-10, f"R+T+A != 1 in {key}")
            self.assertLess(res.energy_flux_residual, 1e-10, f"Energy residual fail in {key}")
            self.assertLess(res.momentum_z_residual, 1e-8, f"Momentum residual fail in {key}")
            if key == "conductor":
                self.assertGreater(res.R_gamma_gamma, 0.80)
                self.assertLess(res.T_gamma_gamma, 1e-10)
                self.assertLess(res.T_gamma_phi, 1e-15)

    def test_task2_direct_boundaries_qpm_inhomogeneous_and_mana(self):
        from experiments.task2 import boundaries_and_mana as bm
        from experiments.task2 import media_properties as mp

        vac = mp.make_vacuum()
        silica = mp.make_dielectric_silica()
        air = mp.make_air()

        # Oblique Vacuum -> Silica Snell refraction (30 deg)
        for pol in ("TE", "TM"):
            r_vs = bm.oblique_interface_scattering(vac, silica, 30.0, omega_ev=2.0, b2_tesla=10.0, polarization=pol)
            snell_err = abs(r_vs["n1_em"] * math.sin(math.radians(30.0)) - r_vs["n2_em"] * math.sin(math.radians(r_vs["theta2_gamma_deg"])))
            self.assertLess(snell_err, 1e-10)
            self.assertLess(r_vs["energy_flux_residual"], 1e-10)
            self.assertLess(r_vs["momentum_z_residual"], 1e-8)
            self.assertLess(r_vs["momentum_x_residual"], 1e-8)

            # Silica -> Vacuum above photon critical angle (~43.3 deg):
            # (a) Photon incident at 60 deg undergoes TIR (kx > omega => converted phi also evanescent in vacuum)
            r_sv_gam = bm.oblique_interface_scattering(
                silica, vac, 60.0, omega_ev=2.0, b1_tesla=10.0, b2_tesla=0.0,
                polarization=pol, incident_channel="gamma",
            )
            self.assertTrue(r_sv_gam["tir_gamma"])
            self.assertGreater(r_sv_gam["R_em"], 0.999)
            self.assertLess(r_sv_gam["T_em"], 1e-12)
            self.assertLess(r_sv_gam["energy_flux_residual"], 1e-10)
            self.assertLess(r_sv_gam["momentum_z_residual"], 1e-8)
            self.assertLess(r_sv_gam["momentum_x_residual"], 1e-8)

            # (b) Magic-field phi incident at 60 deg transmits unrefracted (no ordinary-matter TIR for phi)
            r_sv_phi = bm.oblique_interface_scattering(
                silica, vac, 60.0, omega_ev=2.0, b1_tesla=10.0, b2_tesla=0.0,
                polarization=pol, incident_channel="phi",
            )
            self.assertFalse(r_sv_phi["tir_phi"])
            self.assertAlmostEqual(r_sv_phi["theta2_phi_deg"], 60.0, places=9)
            self.assertGreater(r_sv_phi["T_phi"], 0.999)
            self.assertLess(r_sv_phi["energy_flux_residual"], 1e-10)
            self.assertLess(r_sv_phi["momentum_z_residual"], 1e-8)
            self.assertLess(r_sv_phi["momentum_x_residual"], 1e-8)

        # QPM multilayer enhancement > 1
        qpm = bm.quasi_phase_matching_multilayer(air, n_periods_list=(1, 5), omega_ev=2.0, b_tesla=10.0)
        self.assertGreater(qpm[-1]["qpm_enhancement_factor"], 10.0)
        self.assertLess(qpm[-1]["energy_residual"], 1e-10)

        # Inhomogeneous plasma resonance crossing S-matrix vs ODE
        inhom = bm.inhomogeneous_plasma_resonance_crossing(length_m=20.0, b_tesla=15.0, n_slices_list=(100,))
        self.assertLess(inhom["rel_diff_smatrix_vs_ode"], 1e-6)

        # Mana background independent Delta m_phi^2 regimes
        dm2_exact_90 = 5.0872778197429335e-8
        mana_pts = bm.mana_background_dispersion_scan(
            delta_m2_grid=np.array([-2e-10, 0.0, dm2_exact_90, 5.0]), omega_ev=2.0, b_tesla=10.0
        )
        self.assertEqual(mana_pts[0]["regime"], "tachyonic_instability")
        self.assertEqual(mana_pts[1]["regime"], "propagating")
        self.assertAlmostEqual(mana_pts[2]["P_max_vacuum_formula"], 0.9, places=6)
        self.assertEqual(mana_pts[3]["regime"], "evanescent_cutoff")

        # Dense plasma resonance restoration by positive Delta m_phi^2
        pm_res = bm.plasma_vs_mana_competition(omega_ev=2.0, b_tesla=10.0)
        self.assertGreater(pm_res["restoration_enhancement"], 10.0)
        self.assertGreater(pm_res["P_with_resonant_mana"], 0.45)

    def test_task2_gate2_regression_magnetic_mu_r_oblique_scattering(self):
        from experiments.task2 import coupled_medium_solver as cms
        from experiments.task2 import media_properties as mp

        vac = mp.make_vacuum()
        mag_med = mp.MediumModel(
            key="magnetic_lossy_slab",
            name="Magnetic Lossy Slab",
            selection_criterion="Regression test medium with mu_r != 1",
            citation="Gate 2 regression",
            eps_fn=lambda w: np.full_like(w, 2.2 + 0.04j, dtype=np.complex128),
            mu_fn=lambda w: np.full_like(w, 2.5 + 0.3j, dtype=np.complex128),
        )
        omega = 2.0
        kx_ev = omega * math.sin(math.radians(45.0))
        port = cms.LayerSpec(medium=vac, thickness_m=0.0, b_tesla=0.0)
        slab = cms.LayerSpec(medium=mag_med, thickness_m=1e-3, b_tesla=10.0)
        for pol in ("TE", "TM"):
            res = cms.solve_multilayer_scattering(
                port, [slab], port, omega_ev=omega, kx_ev=kx_ev, polarization=pol, incident_channel="gamma"
            )
            for frac in (res.R_gamma_gamma, res.R_gamma_phi, res.T_gamma_gamma, res.T_gamma_phi, res.absorbed_fraction):
                self.assertGreaterEqual(frac, -1e-12)
                self.assertLessEqual(frac, 1.0 + 1e-12)
            flux_sum = res.R_gamma_gamma + res.R_gamma_phi + res.T_gamma_gamma + res.T_gamma_phi + res.absorbed_fraction
            self.assertLess(abs(flux_sum - 1.0), 1e-10)
            self.assertLess(res.energy_flux_residual, 1e-10)
            self.assertLess(res.momentum_z_residual, 1e-8)
            self.assertLess(res.momentum_x_residual, 1e-8)

    def test_task2_gate2_regression_report_raw_data_consistency(self):
        import csv

        report_text = (REPO_ROOT / "research/notes/task2-medium-em-magic-interaction.md").read_text(encoding="utf-8")
        summary = json.loads(TASK2_SUMMARY_PATH.read_text(encoding="utf-8"))

        # Check Water_100m_B10T raw values vs report table
        w100 = [r for r in summary["phi_penetration_summary"] if r["scenario"] == "Water_100m_B10T"][0]
        self.assertAlmostEqual(w100["gamma_T_gamma"], 6.815712328524153e-13, places=23)
        self.assertAlmostEqual(w100["phi_T_phi"], 0.9999999999999768, places=15)
        self.assertAlmostEqual(w100["phi_attenuation_1_minus_T"], 2.3203661214665772e-14, places=24)
        self.assertAlmostEqual(w100["phi_T_gamma_converted"], 5.889453843753862e-16, places=26)
        for token in ("6.82", "0.9999999999999768", "2.32", "5.89"):
            self.assertIn(token, report_text, f"Task 2 report missing corrected Water_100m value {token}")

        # Check Air 100 T in b_field_scaling.csv vs report (4.28e-8)
        with (TASK2_RESULTS_DIR / "b_field_scaling.csv").open("r", encoding="utf-8") as fh:
            air_100 = [r for r in csv.DictReader(fh) if r["medium"] == "air" and abs(float(r["B_tesla"]) - 100.0) < 1e-6]
        self.assertEqual(len(air_100), 1)
        self.assertAlmostEqual(float(air_100[0]["T_gamma_phi"]), 4.278470921014126e-08, places=10)
        self.assertIn("4.28", report_text)

        # Check mana_dispersion.csv at dm2 = 1e-6 (Pmax = 2.28e-2) and dm2 = 1e-3 (Pmax = 2.34e-8)
        with (TASK2_RESULTS_DIR / "mana_dispersion.csv").open("r", encoding="utf-8") as fh:
            mana_rows = list(csv.DictReader(fh))
        dm_1e6 = [r for r in mana_rows if abs(float(r["delta_m_phi_sq_ev2"]) - 1e-6) < 1e-12][0]
        dm_1e3 = [r for r in mana_rows if abs(float(r["delta_m_phi_sq_ev2"]) - 1e-3) < 1e-9][0]
        self.assertAlmostEqual(float(dm_1e6["P_max_vacuum_formula"]), 0.022845234427670842, places=6)
        self.assertAlmostEqual(float(dm_1e3["P_max_vacuum_formula"]), 2.3384011830864213e-08, places=12)
        self.assertIn("2.28", report_text)
        self.assertIn("2.34", report_text)


if __name__ == "__main__":
    unittest.main()
