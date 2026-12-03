"""Reproducible runner for Task 2: EM-Magic Field Interaction in Real Media.

Executes all physical computations, verification suites, CSV/JSON/environment
exports, and English-labeled matplotlib figures with programmatic zero-glyph-warning checks.

Usage (from repo root C:\\Users\\myoun\\code\\thaumion):
    C:/Users/myoun/.codex/tmp/thaumion-matter-venv/Scripts/python.exe experiments/task2/run_task2.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import warnings
from pathlib import Path

# Idempotently bootstrap REPO_ROOT and REPO_ROOT/experiments onto sys.path
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
_EXPERIMENTS_DIR = _REPO_ROOT / "experiments"
for _p in (str(_REPO_ROOT), str(_EXPERIMENTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from experiments.task2 import (
    DEFAULT_G_EV_INV,
    DEFAULT_G_ME,
    DEFAULT_M_PHI_EV,
    DEFAULT_OMEGA_EV,
    HBARC_EV_M,
    TESLA_EV_SQUARED,
    verify_unit_identities,
)
from experiments.task2.boundaries_and_mana import (
    inhomogeneous_plasma_resonance_crossing,
    mana_background_dispersion_scan,
    mana_interface_and_waveguide_trapping,
    oblique_interface_scattering,
    phi_penetration_ordinary_matter,
    plasma_vs_mana_competition,
    quasi_phase_matching_multilayer,
)
from experiments.task2.coupled_medium_solver import (
    LayerSpec,
    evaluate_medium_slab,
    solve_coupled_dispersion,
    solve_multilayer_scattering,
    solve_two_mode_ode,
    verify_vacuum_baseline,
)
from experiments.task2.media_properties import (
    electron_density_from_wp,
    get_six_media,
    make_air,
    make_conductor_copper,
    make_conductor_silver,
    make_dielectric_silica,
    make_plasma,
    make_vacuum,
    plasma_frequency_ev,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _save_figure_no_glyph_warnings(fig: plt.Figure, out_path: Path, dpi: int = 180) -> None:
    """Save matplotlib figure while trapping any font/glyph warnings as errors."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
    glyph_warns = [
        str(w.message)
        for w in caught
        if any(tok in str(w.message).lower() for tok in ("glyph", "font", "missing from"))
    ]
    if glyph_warns:
        raise RuntimeError(f"Matplotlib glyph/font warning detected in {out_path.name}: {glyph_warns}")


def main() -> None:
    out_dir = _REPO_ROOT / "results" / "task2"
    fig_dir = _REPO_ROOT / "results" / "figures" / "task2"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Configure clean sans-serif font stack available on Windows/Linux without missing glyphs
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "figure.dpi": 150,
    })

    # 1. Baseline & unit verification
    unit_check = verify_unit_identities()
    conv_json = json.loads((_REPO_ROOT / "results" / "conversion-scales.json").read_text(encoding="utf-8"))
    axion_json = json.loads((_REPO_ROOT / "results" / "axion-em-first-study.json").read_text(encoding="utf-8"))
    baseline_check = verify_vacuum_baseline(conv_json, axion_json)
    if not baseline_check["passed"]:
        raise AssertionError(f"Vacuum baseline verification failed: {baseline_check}")

    # 2. Six-medium comparison at benchmark (omega = 2.0 eV, B0 = 10 T, L_ref = 8.10787 m)
    l_ref = 8.107870515998862
    media = get_six_media(plasma_omega_p_ev=1e-5, plasma_nu_c_ev=1e-8)
    silver = make_conductor_silver()

    six_media_rows = []
    for key, med in list(media.items()) + [("silver", silver)]:
        disp = solve_coupled_dispersion(med, omega_ev=DEFAULT_OMEGA_EV, b_tesla=10.0)
        # Physical slab from Vacuum -> Medium(L_ref, B0=10T) -> Vacuum
        res_vac_ports = evaluate_medium_slab(med, l_ref, omega_ev=DEFAULT_OMEGA_EV, b_tesla=10.0, matched_ports=False)
        # Matched-port intrinsic bulk propagation (isolating medium dispersion/loss from entry Fresnel)
        res_matched = evaluate_medium_slab(med, l_ref, omega_ev=DEFAULT_OMEGA_EV, b_tesla=10.0, matched_ports=True)

        # For conductor Cu, also test thin 100 nm film to see finite skin-depth behavior
        res_100nm = None
        if key in ("conductor", "silver"):
            res_100nm = evaluate_medium_slab(med, 100e-9, omega_ev=DEFAULT_OMEGA_EV, b_tesla=10.0, matched_ports=False)

        # 2-mode ODE cross-check for low-reflection/transparent regimes
        # (use min(l_ref, 20*L_coh) so dielectric media with sub-micron L_coh integrate rapidly)
        ode_cmp = None
        ode_diff = None
        ode_len_m = l_ref if not np.isfinite(disp.coherence_length_m) else min(l_ref, 19.0 * disp.coherence_length_m)
        if disp.n_tilde.imag < 0.01 and ode_len_m > 0.0:
            res_matched_ode = (
                res_matched
                if abs(ode_len_m - l_ref) < 1e-12
                else evaluate_medium_slab(med, ode_len_m, omega_ev=DEFAULT_OMEGA_EV, b_tesla=10.0, matched_ports=True)
            )
            ode_res = solve_two_mode_ode(med, ode_len_m, omega_ev=DEFAULT_OMEGA_EV, b_tesla=10.0)
            ode_cmp = ode_res["T_gamma_phi"]
            ode_diff = abs(res_matched_ode.T_gamma_phi - ode_cmp)

        # Assert exact conservation laws
        assert res_vac_ports.energy_flux_residual < 1e-10, f"Energy residual fail in {key}: {res_vac_ports.energy_flux_residual}"
        assert res_vac_ports.momentum_z_residual < 1e-8, f"Momentum residual fail in {key}: {res_vac_ports.momentum_z_residual}"
        assert res_matched.energy_flux_residual < 1e-10
        assert res_matched.momentum_z_residual < 1e-8

        # Naive vacuum formula comparison (showing catastrophic failure in Cu/Air/Water/Silica)
        strength = DEFAULT_G_EV_INV * 10.0 * TESLA_EV_SQUARED
        p_vac_naive = float(0.5)  # since L_ref = L_50 in vacuum

        six_media_rows.append({
            "key": key,
            "name": med.name,
            "citation": med.citation,
            "n_real": float(disp.n_tilde.real),
            "kappa_ext": float(disp.n_tilde.imag),
            "v_phase_c": disp.v_phase_gamma_c,
            "v_group_c": disp.v_group_gamma_c,
            "v_energy_c": disp.v_energy_gamma_c if disp.v_energy_gamma_c is not None else np.nan,
            "brillouin_valid": disp.brillouin_valid,
            "coherence_length_m": disp.coherence_length_m,
            "gamma_atten_length_m": disp.gamma_attenuation_length_m,
            "R_gamma_gamma": res_vac_ports.R_gamma_gamma,
            "R_gamma_phi": res_vac_ports.R_gamma_phi,
            "T_gamma_gamma": res_vac_ports.T_gamma_gamma,
            "T_gamma_phi": res_vac_ports.T_gamma_phi,
            "absorbed_fraction": res_vac_ports.absorbed_fraction,
            "T_gamma_phi_matched": res_matched.T_gamma_phi,
            "T_gamma_phi_2mode_ode": ode_cmp if ode_cmp is not None else np.nan,
            "diff_4comp_vs_2mode_ode": ode_diff if ode_diff is not None else np.nan,
            "naive_vacuum_P": p_vac_naive,
            "T_gamma_phi_100nm": res_100nm.T_gamma_phi if res_100nm is not None else np.nan,
            "energy_residual": res_vac_ports.energy_flux_residual,
            "momentum_z_residual": res_vac_ports.momentum_z_residual,
        })
    _write_csv(out_dir / "six_media_comparison.csv", six_media_rows)

    # 3. Magnetic field scaling B0 in [50 uT, 100 T] for all 6 primary media
    b_grid = np.geomspace(5e-5, 100.0, 28)
    b_rows = []
    for b_val in b_grid:
        for key, med in media.items():
            res = evaluate_medium_slab(med, l_ref, omega_ev=DEFAULT_OMEGA_EV, b_tesla=float(b_val), matched_ports=False)
            assert res.energy_flux_residual < 1e-10
            assert res.momentum_z_residual < 1e-8
            b_rows.append({
                "B_tesla": float(b_val),
                "medium": key,
                "T_gamma_phi": res.T_gamma_phi,
                "R_gamma_phi": res.R_gamma_phi,
                "T_gamma_gamma": res.T_gamma_gamma,
                "R_gamma_gamma": res.R_gamma_gamma,
                "absorbed_fraction": res.absorbed_fraction,
                "energy_residual": res.energy_flux_residual,
                "momentum_z_residual": res.momentum_z_residual,
            })
    _write_csv(out_dir / "b_field_scaling.csv", b_rows)

    # 4. Frequency dispersion scan omega in [1e-4, 10.0] eV
    w_grid = np.geomspace(1e-4, 10.0, 80)
    freq_rows = []
    for w_val in w_grid:
        for key, med in media.items():
            disp = solve_coupled_dispersion(med, omega_ev=float(w_val), b_tesla=10.0)
            freq_rows.append({
                "omega_ev": float(w_val),
                "medium": key,
                "n_real": float(disp.n_tilde.real),
                "kappa_ext": float(disp.n_tilde.imag),
                "v_phase_c": disp.v_phase_gamma_c,
                "v_group_c": disp.v_group_gamma_c,
                "coherence_length_m": disp.coherence_length_m,
                "gamma_atten_length_m": disp.gamma_attenuation_length_m,
            })
    _write_csv(out_dir / "frequency_dispersion.csv", freq_rows)

    # 5. Plasma electron density resonance scan n_e in [1e10, 1e18] cm^-3
    ne_cm3_grid = np.geomspace(1e8, 1e16, 121)
    plasma_rows = []
    for ne_cm3 in ne_cm3_grid:
        wp = plasma_frequency_ev(float(ne_cm3) * 1e6)
        for nu_ratio in (1e-3, 1e-1):
            nu_c = nu_ratio * wp
            p_med = make_plasma(omega_p_ev=wp, nu_c_ev=nu_c)
            res = evaluate_medium_slab(p_med, l_ref, omega_ev=DEFAULT_OMEGA_EV, b_tesla=10.0, matched_ports=False)
            assert res.energy_flux_residual < 1e-10
            plasma_rows.append({
                "n_e_cm3": float(ne_cm3),
                "omega_p_ev": wp,
                "nu_c_over_wp": nu_ratio,
                "T_gamma_phi": res.T_gamma_phi,
                "T_gamma_gamma": res.T_gamma_gamma,
                "absorbed_fraction": res.absorbed_fraction,
                "energy_residual": res.energy_flux_residual,
            })
    _write_csv(out_dir / "plasma_density_resonance.csv", plasma_rows)

    # 6. Oblique incidence Snell refraction & TIR (Vacuum -> Silica and Silica -> Vacuum)
    vac = make_vacuum()
    silica = make_dielectric_silica()
    angles = np.linspace(0.0, 80.0, 33)
    oblique_rows = []
    for ang in angles:
        for pol in ("TE", "TM"):
            row_vs = oblique_interface_scattering(
                vac, silica, float(ang), omega_ev=DEFAULT_OMEGA_EV, b1_tesla=0.0, b2_tesla=10.0,
                polarization=pol, incident_channel="gamma",
            )
            assert row_vs["energy_flux_residual"] < 1e-10
            assert row_vs["momentum_z_residual"] < 1e-8
            assert row_vs["momentum_x_residual"] < 1e-8
            row_vs["interface"] = "vacuum_to_silica"
            oblique_rows.append(row_vs)

            row_sv = oblique_interface_scattering(
                silica, vac, float(ang), omega_ev=DEFAULT_OMEGA_EV, b1_tesla=10.0, b2_tesla=0.0,
                polarization=pol, incident_channel="gamma",
            )
            assert row_sv["energy_flux_residual"] < 1e-10
            assert row_sv["momentum_z_residual"] < 1e-8
            assert row_sv["momentum_x_residual"] < 1e-8
            row_sv["interface"] = "silica_to_vacuum"
            oblique_rows.append(row_sv)
    _write_csv(out_dir / "oblique_refraction.csv", oblique_rows)

    # 7. Phi penetration through ordinary matter + QPM + inhomogeneous plasma + waveguide contrast
    pen_rows = phi_penetration_ordinary_matter(omega_ev=DEFAULT_OMEGA_EV)
    _write_csv(out_dir / "phi_penetration.csv", pen_rows)

    qpm_air = quasi_phase_matching_multilayer(make_air(), n_periods_list=(1, 2, 5, 10, 20, 40), b_tesla=10.0)
    qpm_silica = quasi_phase_matching_multilayer(silica, n_periods_list=(1, 2, 5, 10, 20, 40), b_tesla=10.0)
    for r in qpm_air:
        r["medium"] = "air"
    for r in qpm_silica:
        r["medium"] = "dielectric_silica"
    _write_csv(out_dir / "qpm_multilayer.csv", qpm_air + qpm_silica)

    inhom_res_10T = inhomogeneous_plasma_resonance_crossing(length_m=20.0, b_tesla=15.0, n_slices_list=(100, 200))
    inhom_sweep = []
    for b_lz in (2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 60.0):
        out_lz = inhomogeneous_plasma_resonance_crossing(length_m=20.0, b_tesla=b_lz, n_slices_list=(150,))
        inhom_sweep.append({
            "B_tesla": b_lz,
            "gamma_LZ": out_lz["gamma_landau_zener"],
            "P_landau_zener": out_lz["P_landau_zener"],
            "P_2mode_ode": out_lz["P_2mode_ode"],
            "P_4comp_smatrix": out_lz["P_4comp_smatrix_finest"],
        })
    _write_csv(out_dir / "inhomogeneous_plasma.csv", inhom_sweep)

    # Ordinary-matter EM waveguide contrast: Cu cladding / Vacuum core (10 um)
    cu = make_conductor_copper()
    cu_port = LayerSpec(medium=cu, thickness_m=0.0, b_tesla=0.0)
    vac_port = LayerSpec(medium=vac, thickness_m=0.0, b_tesla=0.0)
    wg_wall = LayerSpec(medium=cu, thickness_m=100e-9, b_tesla=10.0)
    wg_em = solve_multilayer_scattering(vac_port, [wg_wall], vac_port, omega_ev=DEFAULT_OMEGA_EV, kx_ev=0.5 * DEFAULT_OMEGA_EV, polarization="TE", incident_channel="gamma")
    wg_phi = solve_multilayer_scattering(vac_port, [wg_wall], vac_port, omega_ev=DEFAULT_OMEGA_EV, kx_ev=0.5 * DEFAULT_OMEGA_EV, polarization="TE", incident_channel="phi")

    # 8. Independent Mana-Background Delta m_phi^2 effects
    mana_rows = mana_background_dispersion_scan(omega_ev=DEFAULT_OMEGA_EV, b_tesla=10.0)
    _write_csv(out_dir / "mana_dispersion.csv", mana_rows)

    mana_trap = mana_interface_and_waveguide_trapping(omega_ev=1e-3)
    _write_csv(out_dir / "mana_barrier_trapping.csv", mana_trap["barrier_scan"])

    plasma_mana = plasma_vs_mana_competition(omega_ev=DEFAULT_OMEGA_EV, b_tesla=10.0, length_m=l_ref)
    _write_csv(out_dir / "plasma_vs_mana.csv", plasma_mana["sweep"])

    # ---------------- Visualizations (English-only labels) ----------------

    # Figure 1: Six-medium dispersion, B0 scaling, and energy partition at 2 eV, 10 T
    fig1, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), constrained_layout=True)
    colors = {
        "vacuum": "#222222",
        "air": "#1f77b4",
        "water": "#17becf",
        "dielectric": "#2ca02c",
        "conductor": "#d62728",
        "plasma": "#9467bd",
    }
    labels = {
        "vacuum": "Vacuum",
        "air": "Air (1 atm)",
        "water": "Water (H2O)",
        "dielectric": "Silica (SiO2)",
        "conductor": "Copper (Cu)",
        "plasma": "Resonant Plasma",
    }
    for key in ("air", "water", "dielectric", "conductor", "plasma"):
        sub = [r for r in freq_rows if r["medium"] == key]
        ws = [r["omega_ev"] for r in sub]
        ks = [max(r["kappa_ext"], 1e-16) for r in sub]
        axes[0].loglog(ws, ks, color=colors[key], lw=1.8, label=labels[key])
    axes[0].axvline(DEFAULT_OMEGA_EV, color="gray", ls="--", lw=1.0, label="2.0 eV benchmark")
    axes[0].set(
        xlabel="Photon energy omega [eV]",
        ylabel="Extinction coefficient kappa_ext",
        title="Broadband absorption/extinction across media",
        ylim=(1e-16, 1e3),
    )
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower left")

    for key in ("vacuum", "plasma", "air", "water", "dielectric", "conductor"):
        sub = [r for r in b_rows if r["medium"] == key]
        bs = [r["B_tesla"] for r in sub]
        ps = [max(r["T_gamma_phi"], 1e-28) for r in sub]
        axes[1].loglog(bs, ps, color=colors[key], lw=1.8, label=labels[key])
    axes[1].set(
        xlabel="Transverse magnetic field B0 [T]",
        ylabel="Flux-normalized conversion T(gamma -> phi)",
        title="Conversion vs B0 (L = 8.11 m, omega = 2.0 eV)",
        ylim=(1e-26, 2.0),
    )
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend(fontsize=8, loc="lower right")

    m_keys = ["vacuum", "plasma", "air", "water", "dielectric", "conductor"]
    by_k = {r["key"]: r for r in six_media_rows}
    x_pos = np.arange(len(m_keys))
    r_vals = [by_k[k]["R_gamma_gamma"] for k in m_keys]
    t_g_vals = [by_k[k]["T_gamma_gamma"] for k in m_keys]
    t_p_vals = [by_k[k]["T_gamma_phi"] for k in m_keys]
    abs_vals = [by_k[k]["absorbed_fraction"] for k in m_keys]
    axes[2].bar(x_pos, r_vals, label="Reflected EM (R_gg)", color="#7f7f7f")
    axes[2].bar(x_pos, t_g_vals, bottom=r_vals, label="Transmitted EM (T_gg)", color="#1f77b4")
    bot2 = np.array(r_vals) + np.array(t_g_vals)
    axes[2].bar(x_pos, t_p_vals, bottom=bot2, label="Converted phi (T_gp)", color="#ff7f0e")
    bot3 = bot2 + np.array(t_p_vals)
    axes[2].bar(x_pos, abs_vals, bottom=bot3, label="Medium absorption (A)", color="#d62728")
    axes[2].set_xticks(x_pos)
    bar_labels = {
        "vacuum": "Vacuum",
        "plasma": "Resonant\nPlasma",
        "air": "Air",
        "water": "Water",
        "dielectric": "Silica",
        "conductor": "Copper",
    }
    axes[2].set_xticklabels([bar_labels[k] for k in m_keys], fontsize=8.5)
    axes[2].set(
        ylabel="Energy flux fraction (sum = 1.0)",
        title="Flux partition at B0 = 10 T, L = 8.11 m",
        ylim=(0.0, 1.28),
    )
    axes[2].legend(fontsize=8, loc="upper center", ncol=2)
    _save_figure_no_glyph_warnings(fig1, fig_dir / "fig1_six_media_dispersion_and_conversion.png")

    # Figure 2: Plasma resonance, QPM, and Inhomogeneous Landau-Zener crossing
    fig2, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), constrained_layout=True)
    for nu_r, ls, lbl in [(1e-3, "-", "nu_c / wp = 1e-3"), (1e-1, "--", "nu_c / wp = 1e-1")]:
        sub = [r for r in plasma_rows if abs(r["nu_c_over_wp"] - nu_r) < 1e-9]
        axes[0].loglog([r["n_e_cm3"] for r in sub], [max(r["T_gamma_phi"], 1e-16) for r in sub], ls=ls, lw=1.8, label=lbl)
    ne_res_cm3 = electron_density_from_wp(DEFAULT_M_PHI_EV) * 1e-6
    axes[0].axvline(ne_res_cm3, color="black", ls=":", lw=1.2, label="Resonance wp = m_phi")
    axes[0].set(
        xlabel="Electron density n_e [cm^-3]",
        ylabel="Conversion efficiency T(gamma -> phi)",
        title="Plasma resonance tuning (B0 = 10 T, L = 8.11 m)",
        ylim=(1e-12, 2.0),
    )
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].loglog([r["n_periods"] for r in qpm_air], [r["T_gamma_phi_QPM"] for r in qpm_air], "o-", label="Air QPM (+B0/-B0)")
    axes[1].loglog([r["n_periods"] for r in qpm_air], [r["T_gamma_phi_uniform"] for r in qpm_air], "o--", label="Air uniform B0")
    axes[1].loglog([r["n_periods"] for r in qpm_silica], [r["T_gamma_phi_QPM"] for r in qpm_silica], "s-", label="Silica QPM (+B0/-B0)")
    axes[1].loglog([r["n_periods"] for r in qpm_silica], [r["T_gamma_phi_uniform"] for r in qpm_silica], "s--", label="Silica uniform B0")
    axes[1].set(
        xlabel="Number of QPM periods N",
        ylabel="Conversion efficiency T(gamma -> phi)",
        title="Quasi-phase matching in dispersive media",
    )
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend(fontsize=8)

    axes[2].plot([r["B_tesla"] for r in inhom_sweep], [r["P_landau_zener"] for r in inhom_sweep], "-", lw=2.0, label="Landau-Zener analytic")
    axes[2].plot([r["B_tesla"] for r in inhom_sweep], [r["P_2mode_ode"] for r in inhom_sweep], "--", lw=1.8, label="2-mode inhomogeneous ODE")
    axes[2].plot([r["B_tesla"] for r in inhom_sweep], [r["P_4comp_smatrix"] for r in inhom_sweep], "o", ms=5, label="4-component S-matrix")
    axes[2].set(
        xlabel="Magnetic field B0 [T]",
        ylabel="Resonance-crossing conversion probability",
        title="Inhomogeneous plasma ramp (L = 20 m)",
    )
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(fontsize=8)
    _save_figure_no_glyph_warnings(fig2, fig_dir / "fig2_plasma_resonance_and_qpm.png")

    # Figure 3: Oblique interfaces (Snell refraction, TIR, momentum) & phi penetration
    fig3, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), constrained_layout=True)
    vs_te = [r for r in oblique_rows if r["interface"] == "vacuum_to_silica" and r["polarization"] == "TE"]
    vs_tm = [r for r in oblique_rows if r["interface"] == "vacuum_to_silica" and r["polarization"] == "TM"]
    sv_te = [r for r in oblique_rows if r["interface"] == "silica_to_vacuum" and r["polarization"] == "TE"]
    sv_tm = [r for r in oblique_rows if r["interface"] == "silica_to_vacuum" and r["polarization"] == "TM"]

    axes[0].plot([r["theta1_deg"] for r in vs_te], [r["theta2_gamma_deg"] for r in vs_te], "-", lw=1.8, label="Photon theta_2 (Snell)")
    axes[0].plot([r["theta1_deg"] for r in vs_te], [r["theta2_phi_deg"] for r in vs_te], "--", lw=1.8, label="Magic field theta_2 (unrefracted)")
    axes[0].set(
        xlabel="Incident angle theta_1 [deg]",
        ylabel="Refracted angle theta_2 [deg]",
        title="Vacuum -> Silica Snell refraction (2.0 eV)",
    )
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].plot([r["theta1_deg"] for r in sv_te], [r["R_em"] for r in sv_te], "-", lw=1.8, label="TE Reflectance R_gg")
    axes[1].plot([r["theta1_deg"] for r in sv_tm], [r["R_em"] for r in sv_tm], "-.", lw=1.5, label="TM Reflectance R_gg (Brewster)")
    axes[1].plot([r["theta1_deg"] for r in sv_tm], [abs(r["surface_force_z_norm"]) for r in sv_tm], ":", lw=2.0, label="TM |normal surface stress|")
    axes[1].axvline(np.rad2deg(np.arcsin(1.0 / 1.4574)), color="red", ls=":", lw=1.0, label="Critical angle (43.3 deg)")
    axes[1].set(
        xlabel="Incident angle theta_1 [deg]",
        ylabel="Fraction / normalized force",
        title="Silica -> Vacuum TIR & boundary stress",
    )
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)

    x_pen = np.arange(len(pen_rows))
    axes[2].semilogy(x_pen, [max(r["phi_T_phi"], 1e-30) for r in pen_rows], "o-", lw=1.8, label="Magic field T(phi -> phi)")
    axes[2].semilogy(x_pen, [max(r["gamma_T_gamma"], 1e-30) for r in pen_rows], "s--", lw=1.8, label="Photon T(gamma -> gamma)")
    axes[2].set_xticks(x_pen)
    axes[2].set_xticklabels([r["scenario"].replace("_", "\n") for r in pen_rows], fontsize=7)
    axes[2].set(
        ylabel="Transmission probability",
        title="Penetration through opaque ordinary matter",
        ylim=(1e-31, 3.0),
    )
    axes[2].grid(True, which="both", alpha=0.25)
    axes[2].legend(fontsize=8)
    _save_figure_no_glyph_warnings(fig3, fig_dir / "fig3_oblique_interfaces_and_penetration.png")

    # Figure 4: Independent mana-background Delta m_phi^2 effects
    fig4, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), constrained_layout=True)
    pos_mana = [r for r in mana_rows if r["delta_m_phi_sq_ev2"] > 0.0]
    axes[0].loglog([r["delta_m_phi_sq_ev2"] for r in pos_mana], [max(r["T_gamma_phi_Lref"], 1e-22) for r in pos_mana], "-", lw=2.0, label="4-comp S-matrix (L=8.11 m)")
    axes[0].loglog([r["delta_m_phi_sq_ev2"] for r in pos_mana], [max(r["P_max_vacuum_formula"], 1e-22) for r in pos_mana], "--", lw=1.5, label="Max envelope P_max")
    axes[0].axvline(plasma_mana["delta_m2_90pct_analytic_ev2"], color="black", ls=":", label="90% cutoff (5.09e-8 eV^2)")
    axes[0].set(
        xlabel="Mana mass shift Delta m_phi^2 [eV^2]",
        ylabel="Conversion efficiency",
        title="Dense-mana conversion suppression (10 T, 2 eV)",
        ylim=(1e-18, 2.0),
    )
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8)

    bar_rows = mana_trap["barrier_scan"]
    axes[1].semilogy([r["thickness_over_delta"] for r in bar_rows], [r["T_phi_phi"] for r in bar_rows], "o-", lw=1.8, label="Tunneling T(phi -> phi)")
    axes[1].semilogy([r["thickness_over_delta"] for r in bar_rows], [r["R_phi_phi"] for r in bar_rows], "s--", lw=1.8, label="Reflection R(phi -> phi)")
    axes[1].set(
        xlabel="Mana wall thickness / evanescent depth",
        ylabel="Probability",
        title="Mana barrier reflection & tunneling (1 meV)",
    )
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend(fontsize=8)

    pm_rows = [r for r in plasma_mana["sweep"] if r["delta_m_phi_sq_ev2"] > 0.0]
    axes[2].loglog([r["delta_m_phi_sq_ev2"] for r in pm_rows], [max(r["T_gamma_phi"], 1e-14) for r in pm_rows], "-", lw=1.8, label="Plasma (wp=1e-3 eV) + Mana")
    axes[2].axvline(plasma_mana["delta_m2_resonance_ev2"], color="red", ls=":", lw=1.3, label="Resonance wp^2 = m_eff^2")
    axes[2].set(
        xlabel="Mana mass shift Delta m_phi^2 [eV^2]",
        ylabel="Conversion efficiency T(gamma -> phi)",
        title="Plasma-mana resonance restoration",
        ylim=(1e-10, 2.0),
    )
    axes[2].grid(True, which="both", alpha=0.25)
    axes[2].legend(fontsize=8)
    _save_figure_no_glyph_warnings(fig4, fig_dir / "fig4_mana_background_effects.png")

    # 9. Write environment.txt and summary.json
    env_text = (
        f"python={platform.python_version()}\n"
        f"platform={platform.platform()}\n"
        f"numpy={np.__version__}\n"
        f"scipy={scipy.__version__}\n"
        f"matplotlib={matplotlib.__version__}\n"
    )
    (out_dir / "environment.txt").write_text(env_text, encoding="utf-8")

    # Compute SHA256 hashes of Task 2 modules for reproducibility tracking
    module_hashes = {}
    for fname in ("__init__.py", "media_properties.py", "coupled_medium_solver.py", "boundaries_and_mana.py", "run_task2.py"):
        fpath = _THIS_FILE.parent / fname
        module_hashes[fname] = hashlib.sha256(fpath.read_bytes()).hexdigest()

    # Summarize peak conservation residuals across all evaluated runs
    max_energy_res = max(
        [baseline_check["max_energy_flux_residual"]]
        + [r["energy_residual"] for r in six_media_rows]
        + [r["energy_residual"] for r in b_rows]
        + [r["energy_flux_residual"] for r in oblique_rows]
        + [r["energy_residual_phi"] for r in pen_rows]
    )
    max_mom_res = max(
        [baseline_check["max_momentum_z_residual"]]
        + [r["momentum_z_residual"] for r in six_media_rows]
        + [r["momentum_z_residual"] for r in b_rows]
        + [r["momentum_z_residual"] for r in oblique_rows]
        + [r["momentum_x_residual"] for r in oblique_rows]
        + [r["momentum_residual_phi"] for r in pen_rows]
    )

    summary = {
        "task": "Task 2: EM-Magic Field Interaction in Real Dispersive Media",
        "baseline_parameters": {
            "m_phi_eV": DEFAULT_M_PHI_EV,
            "g_me": DEFAULT_G_ME,
            "g_eV_inv": DEFAULT_G_EV_INV,
            "omega_benchmark_eV": DEFAULT_OMEGA_EV,
            "L_ref_m": l_ref,
        },
        "unit_identity_check": unit_check,
        "vacuum_baseline_check": baseline_check,
        "conservation_verification": {
            "max_energy_flux_residual": float(max_energy_res),
            "max_momentum_residual": float(max_mom_res),
            "energy_tolerance": 1e-10,
            "momentum_tolerance": 1e-8,
            "all_passed": bool(max_energy_res < 1e-10 and max_mom_res < 1e-8),
        },
        "six_media_benchmark_2eV_10T": six_media_rows,
        "plasma_resonance_benchmark": {
            "resonant_omega_p_eV": DEFAULT_M_PHI_EV,
            "resonant_n_e_m3": electron_density_from_wp(DEFAULT_M_PHI_EV),
            "resonant_n_e_cm3": electron_density_from_wp(DEFAULT_M_PHI_EV) * 1e-6,
            "peak_T_gamma_phi_nu1e-3": max(
                r["T_gamma_phi"] for r in plasma_rows if abs(r["nu_c_over_wp"] - 1e-3) < 1e-9
            ),
        },
        "qpm_benchmark": {
            "air_40_periods_enhancement": qpm_air[-1]["qpm_enhancement_factor"],
            "air_40_periods_T_gamma_phi": qpm_air[-1]["T_gamma_phi_QPM"],
            "silica_40_periods_enhancement": qpm_silica[-1]["qpm_enhancement_factor"],
        },
        "inhomogeneous_plasma_crossing": inhom_res_10T,
        "waveguide_ordinary_matter_contrast": {
            "cu_100nm_wall_gamma_T": wg_em.T_gamma_gamma,
            "cu_100nm_wall_gamma_R": wg_em.R_gamma_gamma,
            "cu_100nm_wall_phi_T": wg_phi.T_gamma_phi,
            "cu_100nm_wall_phi_R": wg_phi.R_gamma_phi,
        },
        "phi_penetration_summary": pen_rows,
        "mana_background_summary": {
            "tachyonic_threshold_eV2": -(DEFAULT_M_PHI_EV**2),
            "cutoff_threshold_at_2eV_eV2": DEFAULT_OMEGA_EV**2 - DEFAULT_M_PHI_EV**2,
            "mana_trapping_1meV": mana_trap,
            "plasma_vs_mana_restoration": {
                "wp_dense_ev": plasma_mana["wp_dense_ev"],
                "delta_m2_resonance_ev2": plasma_mana["delta_m2_resonance_ev2"],
                "P_without_mana": plasma_mana["P_without_mana"],
                "P_with_resonant_mana": plasma_mana["P_with_resonant_mana"],
                "restoration_enhancement": plasma_mana["restoration_enhancement"],
                "m_eff_sq_90pct_analytic_ev2": plasma_mana["m_eff_sq_90pct_analytic_ev2"],
                "delta_m2_90pct_analytic_ev2": plasma_mana["delta_m2_90pct_analytic_ev2"],
            },
        },
        "module_sha256": module_hashes,
        "figures_generated": [
            "results/figures/task2/fig1_six_media_dispersion_and_conversion.png",
            "results/figures/task2/fig2_plasma_resonance_and_qpm.png",
            "results/figures/task2/fig3_oblique_interfaces_and_penetration.png",
            "results/figures/task2/fig4_mana_background_effects.png",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Task 2 completed cleanly.")
    print(f"Max energy residual: {max_energy_res:.3e} | Max momentum residual: {max_mom_res:.3e}")
    print(f"Vacuum check passed: {baseline_check['passed']} (max err vs JSON: {baseline_check['max_err_vs_conversion_json']:.3e})")


if __name__ == "__main__":
    main()
