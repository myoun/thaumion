"""Reproducible end-to-end runner for Task 1: Model A matter properties,
physical scales, droplet/EOS physics, and energy storage evaluation.

Execution from repository root:
    C:/Users/myoun/.codex/tmp/thaumion-matter-venv/Scripts/python.exe experiments/task1/run_task1.py
or:
    C:/Users/myoun/.codex/tmp/thaumion-matter-venv/Scripts/python.exe -m experiments.task1.run_task1
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
import warnings
from pathlib import Path
from typing import Any

# Idempotent sys.path bootstrap before importing package-relative / baseline modules
_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXPERIMENTS_DIR = _REPO_ROOT / "experiments"
for _p in (str(_REPO_ROOT), str(_EXPERIMENTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if __package__ in (None, ""):
    from experiments.task1 import droplet_and_eos, energy_storage, model_a_physics, parameter_scan
else:
    from . import droplet_and_eos, energy_storage, model_a_physics, parameter_scan

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _assert_no_matplotlib_glyph_warnings(caught: list[warnings.WarningMessage]) -> None:
    glyph_warnings = [
        str(w.message)
        for w in caught
        if ("glyph" in str(w.message).lower()) or ("missing from font" in str(w.message).lower())
    ]
    if glyph_warnings:
        raise RuntimeError(f"Matplotlib glyph/font warning detected: {glyph_warnings}")


def plot_task1_figures(
    scan_res: dict[str, Any],
    droplet_res: dict[str, Any],
    storage_res: dict[str, Any],
    fig_dir: Path,
) -> list[str]:
    """Generate all Task 1 figures with English-only labels and strict zero-glyph-warning checks."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
    })

    saved_files: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # ------------------------------------------------------------------
        # Figure 1: Parameter Space, Contact/Naturalness & EM Diagnostic
        # ------------------------------------------------------------------
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

        g2 = scan_res["grid_2d_lam4_ratio_fine"]
        l4 = g2["lam4_grid"]
        lr = g2["lr_grid"]
        stat = g2["status"]
        cmap1 = matplotlib.colors.ListedColormap(["#404040", "#d62728", "#ff7f0e", "#9467bd", "#1f77b4", "#2ca02c"])
        axes[0].pcolormesh(l4, lr, stat.T, cmap=cmap1, vmin=-0.5, vmax=5.5, shading="auto", alpha=0.84)
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].plot(l4, 1.0 / (np.sqrt(3.0 / 16.0) * l4), "k--", lw=1.4, label="False vacuum xi=3/16")
        axes[0].plot(l4, 1.0 / (np.sqrt(10.0) * l4), "k:", lw=1.4, label="NR boundary xi=10")
        axes[0].axvline(2.0 / 15.0, color="white", ls="-.", lw=1.4, label="EFT rho_sat/Lambda^2=0.1")
        axes[0].set(
            xlabel="Attractive coupling lambda_4",
            ylabel="Cutoff ratio Lambda / M (lambda_6 = 1)",
            title="EFT Validity (green=NR, blue=Q-ball)",
            xlim=(1e-6, 15.0),
            ylim=(1.5, 1e4),
        )
        axes[0].legend(loc="lower left")

        mk = scan_res["grid_2d_mass_kappa_fine"]
        cmap2 = matplotlib.colors.ListedColormap(["#d9d9d9", "#1f77b4", "#2ca02c"])
        axes[1].pcolormesh(mk["m_grid"], mk["k_grid"], mk["status"].T, cmap=cmap2, vmin=-0.5, vmax=2.5, shading="auto", alpha=0.88)
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        # Plot representative sets (use distinct sizes/styles when Set A & D share (M, kappa))
        markers_cfg = [
            ("o", 8.5, "tab:cyan"),
            ("o", 7.0, "tab:orange"),
            ("s", 7.0, "tab:red"),
            ("+", 9.5, "white"),
        ]
        for rs, (mk_sym, mk_sz, mk_col) in zip(scan_res["representative_sets"], markers_cfg):
            pm = rs["params"]
            axes[1].plot(pm["M_eV"], pm["kappa"], mk_sym, ms=mk_sz, color=mk_col, mec="black", mew=1.3, label=rs["name"].replace("_", " "))
        axes[1].set(
            xlabel="Mana mass M [eV]",
            ylabel="Portal coupling kappa",
            title="Portal & Contact Valid (green=EM-transp, blue=EM-supp)",
            xlim=(1e-6, 1e9),
            ylim=(1e-20, 1.0),
        )
        axes[1].legend(loc="lower left", fontsize=6.8)

        mlr = scan_res["grid_2d_mass_ratio"]
        u_log = np.log10(np.maximum(mlr["u_bind_j_m3"], 1e-40))
        cs = axes[2].contourf(mlr["m_grid"], mlr["lr_grid"], u_log.T, levels=np.linspace(-30, 30, 21), cmap="viridis", extend="both")
        r_gr_log = np.log10(mlr["r_gr_0p2_m"])
        c_gr = axes[2].contour(mlr["m_grid"], mlr["lr_grid"], r_gr_log.T, levels=[6, 10], colors="white", linestyles="--", linewidths=1.1)
        axes[2].clabel(c_gr, fmt=lambda v: f"R_GR=1e{int(v)}m", fontsize=7.2, manual=[(8e4, 60.0), (5e6, 60.0)])
        axes[2].text(1e-2, 1.5e3, "Excluded: false vacuum\n(xi < 3/16)", fontsize=8.0, color="dimgray", ha="center")
        axes[2].set_xscale("log")
        axes[2].set_yscale("log")
        axes[2].set(
            xlabel="Mana mass M [eV]",
            ylabel="Cutoff ratio Lambda / M (lambda_4 = 0.01)",
            title="SI log10(u_bind [J/m^3]) & GR Ceiling",
        )
        fig.colorbar(cs, ax=axes[2], label="log10(u_bind [J/m^3])")

        p1 = fig_dir / "parameter_space_and_em_window.png"
        fig.savefig(p1, dpi=170)
        plt.close(fig)
        saved_files.append(str(p1))

        # ------------------------------------------------------------------
        # Figure 2: Relativistic vs NR EOS & Impossibility Walls
        # ------------------------------------------------------------------
        fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0), constrained_layout=True)

        rc = scan_res["rel_vs_nr"]["xi_curve"]
        axes[0, 0].semilogx(rc["xi"], rc["b_eff_over_b_naive"], lw=2.0, label="b_eff / b_naive")
        axes[0, 0].semilogx(rc["xi"], rc["n_sat_rel_over_nr"], "--", lw=2.0, label="n_sat(rel) / n_sat(NR)")
        axes[0, 0].semilogx(rc["xi"], np.array(rc["e_bind_over_M_rel"]) / np.array(rc["e_bind_over_M_nr"]), ":", lw=2.2, label="e_bind(rel) / e_bind(NR)")
        axes[0, 0].axvline(10.0, color="gray", ls="--", lw=1.1, label="NR threshold xi=10")
        axes[0, 0].axvline(0.25, color="tab:red", ls=":", lw=1.1, label="Monotonic vacuum xi=1/4")
        axes[0, 0].set(xlabel="Dimensionless parameter xi", ylabel="Ratio", title="Relativistic vs Naive NR Saturation", ylim=(-0.2, 2.1))
        axes[0, 0].legend()

        ds1 = scan_res["rel_vs_nr"]["density_sweeps"]["xi_1"]
        ds100 = scan_res["rel_vs_nr"]["density_sweeps"]["xi_100"]
        axes[0, 1].loglog(ds1["rho_over_rho_sat"], ds1["cs2_rel"], lw=2.1, label="Relativistic c_s^2 (xi=1)")
        axes[0, 1].loglog(ds1["rho_over_rho_sat"], np.maximum(ds1["cs2_nr"], 1e-6), "--", lw=1.8, label="NR c_s^2 (xi=1)")
        axes[0, 1].loglog(ds100["rho_over_rho_sat"], ds100["cs2_rel"], lw=2.1, label="Relativistic c_s^2 (xi=100)")
        axes[0, 1].axhline(1.0, color="tab:red", ls="--", lw=1.1, label="Causality limit c_s^2=1")
        axes[0, 1].axhline(0.5, color="gray", ls=":", lw=1.1, label="Asymptotic c_s^2=1/2")
        axes[0, 1].set(xlabel="Density ratio rho / rho_sat", ylabel="Sound speed squared c_s^2", title="Sound Speed & Causality Across Density", ylim=(1e-4, 2.0))
        axes[0, 1].legend()

        mask_hi = np.array(ds1["rho_over_rho_sat"]) >= 1.05
        r_hi = np.array(ds1["rho_over_rho_sat"])[mask_hi]
        axes[1, 0].loglog(r_hi, np.abs(np.array(ds1["P_rel"])[mask_hi]), lw=2.1, label="Pressure P (xi=1, rel)")
        axes[1, 0].loglog(r_hi, np.abs(np.array(ds1["u_excess_rel"])[mask_hi]), "--", lw=2.0, label="|u - M*n| (xi=1, rel)")
        axes[1, 0].loglog(r_hi, np.abs(np.array(ds1["u_excess_nr"])[mask_hi]), ":", lw=2.2, label="|u_NR| (xi=1, NR)")
        axes[1, 0].set(xlabel="Density ratio rho / rho_sat (above sat)", ylabel="Magnitude in natural units (M=1)", title="Relativistic vs NR EOS at High Density", xlim=(1.05, 100.0))
        axes[1, 0].legend()

        wl = scan_res["walls_and_lam6"]
        axes[1, 1].loglog(wl["M_eV"], wl["max_u_bind_J_m3_Rel_EFT"], lw=2.2, label="Max u_bind (Relativistic EFT, xi>=1/4)")
        axes[1, 1].loglog(wl["M_eV"], wl["max_u_bind_J_m3_NR_EFT"], "--", lw=2.0, label="Max u_bind (NR EFT, xi>=10)")
        axes[1, 1].axhline(2e9, color="tab:orange", ls=":", lw=1.3, label="Li-ion (2e9 J/m^3)")
        axes[1, 1].axhline(3.5e10, color="tab:red", ls="-.", lw=1.3, label="Hydrocarbon (3.5e10 J/m^3)")
        axes[1, 1].set(xlabel="Mana particle mass M [eV]", ylabel="Max binding energy density [J/m^3]", title="EFT Energy-Density Upper Wall vs Mass M")
        axes[1, 1].legend()

        p2 = fig_dir / "rel_vs_nr_eos_and_scales.png"
        fig.savefig(p2, dpi=170)
        plt.close(fig)
        saved_files.append(str(p2))

        # ------------------------------------------------------------------
        # Figure 3: 1D Interface Profiles & 3D Q-Ball / GPP Droplet Branch
        # ------------------------------------------------------------------
        fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), constrained_layout=True)

        ip = droplet_res["interface_profiles_for_plot"]
        axes[0].plot(ip["xi10_x_over_ell0"], ip["xi10_rho_norm"], lw=2.2, label="BVP xi=10")
        x_th = np.array(ip["xi10_x_over_ell0"])
        axes[0].plot(x_th, 1.0 / (1.0 + np.exp(2.0 * x_th)), "--", lw=1.6, label="Exact kink 1/(1+exp(2x/ell_0))")
        axes[0].axhline(0.9, color="gray", ls=":", lw=1.0)
        axes[0].axhline(0.1, color="gray", ls=":", lw=1.0)
        axes[0].set(xlabel="Position x / ell_0", ylabel="rho(x) / rho_sat", title="1D Liquid-Vacuum Interface BVP", xlim=(-5.0, 5.0))
        axes[0].legend()

        qb10 = droplet_res["qball_3d_xi10"]["branch"]
        qb05 = droplet_res["qball_3d_xi0p5"]["branch"]
        axes[1].semilogx([b["Q_tilde"] for b in qb10], [b["omega_tilde"] for b in qb10], "o-", ms=3.5, lw=1.8, label="3D Q-ball xi=10")
        axes[1].semilogx([b["Q_tilde"] for b in qb05], [b["omega_tilde"] for b in qb05], "s--", ms=3.5, lw=1.8, label="3D Q-ball xi=0.5")
        axes[1].axhline(1.0, color="tab:red", ls=":", lw=1.2, label="Free continuum mu/M=1")
        axes[1].set(xlabel="Dimensionless charge Q_tilde = lam4 * Q", ylabel="Chemical potential mu_rel / M", title="3D Relativistic Q-ball Branch & N_min Cusp")
        axes[1].legend()

        gpp_b = droplet_res["gpp_3d_nr_branch"]["dimless_gpp_branch"]
        axes[2].plot([b["N"] for b in gpp_b], [b["E_tot"] for b in gpp_b], "o-", ms=4.5, lw=2.0, label="3D NR GPP (b_tilde=0.25)")
        axes[2].axvline(droplet_res["gpp_3d_nr_branch"]["N_min_dimless_b0p25"], color="tab:red", ls="--", lw=1.3, label=f"N_min={droplet_res['gpp_3d_nr_branch']['N_min_dimless_b0p25']:.2f}")
        axes[2].axhline(0.0, color="gray", ls=":", lw=1.1)
        axes[2].set(xlabel="Dimensionless particle number N", ylabel="Total energy E_tot (dimless)", title="3D Droplet Binding Down to Evaporation Limit")
        axes[2].legend()

        p3 = fig_dir / "interface_1d_and_3d_droplets.png"
        fig.savefig(p3, dpi=170)
        plt.close(fig)
        saved_files.append(str(p3))

        # ------------------------------------------------------------------
        # Figure 4: U(1) Breathing Conservation & Quantitative Storage Capacity
        # ------------------------------------------------------------------
        fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), constrained_layout=True)

        u1 = storage_res["u1_conservation_and_breathing"]
        axes[0].plot(u1["times"], u1["n_center_series"], lw=1.8, color="tab:blue")
        axes[0].set(
            xlabel="Dimensionless time t",
            ylabel="Central density n(0, t)",
            title=f"3D Breathing Mode (U(1) drift={u1['max_u1_norm_drift']:.1e})",
        )

        # Storage comparison bar/scatter (J/kg vs J/m^3)
        st_eval = storage_res["storage_evaluation"]
        conv_b = st_eval["conventional_storage_benchmarks"]
        for label, vals in conv_b.items():
            axes[1].loglog(vals["J_per_kg"], vals["J_per_m3"], "D", ms=7.0, label=label.replace("_", " "))
        for rep in st_eval["representative_storage_metrics"]:
            # Plot confined compression upper bound and dynamic 10% oscillation ceiling
            jkg_dyn = rep["portal_accessibility"]["dynamical_mode_upper_bound_J_per_kg"]
            jm3_dyn = rep["collective_modes_R1m"]["osc_linear_10pct_J_per_m3"]
            axes[1].loglog(jkg_dyn, jm3_dyn, "o", ms=7.5, label=f"{rep['name'][:6]} dyn-10% osc")
            jkg_cmp = rep["portal_accessibility"]["confined_compression_upper_bound_J_per_kg"]
            jm3_cmp = rep["portal_accessibility"]["confined_compression_upper_bound_J_per_m3"]
            if jkg_cmp > 0 and jm3_cmp > 0:
                axes[1].loglog(jkg_cmp, jm3_cmp, "^", ms=7.5, label=f"{rep['name'][:6]} confined comp")
        axes[1].set(
            xlabel="Specific energy [J/kg]",
            ylabel="Volumetric energy density [J/m^3]",
            title="Storage Capacity Upper Bounds vs Benchmarks",
        )
        axes[1].legend(fontsize=6.3, loc="lower left")

        # Size scaling (E_net_bind vs R)
        for rep in st_eval["representative_storage_metrics"]:
            sc = rep["size_scaling"]
            rs = [row["R_m"] for row in sc]
            es = [max(row["osc_10pct_capacity_J"], 1e-30) for row in sc]
            axes[2].loglog(rs, es, "o-", lw=1.8, ms=4.0, label=rep["name"].replace("_", " "))
        for lvl, name in ((1.0, "1 J"), (1e3, "1 kJ"), (1e6, "1 MJ"), (1e9, "1 GJ")):
            axes[2].axhline(lvl, color="gray", ls=":", lw=0.9)
            axes[2].text(1.5e-2, lvl * 1.3, name, fontsize=7.5, color="dimgray")
        axes[2].set(xlabel="Droplet radius R [m]", ylabel="10% oscillation capacity [J]", title="Droplet Size Scaling (cm to km)")
        axes[2].legend(fontsize=6.8, loc="lower right")

        p4 = fig_dir / "energy_storage_and_u1_breathing.png"
        fig.savefig(p4, dpi=170)
        plt.close(fig)
        saved_files.append(str(p4))

        _assert_no_matplotlib_glyph_warnings(caught)

    return saved_files


def export_csv_tables(scan_res: dict[str, Any], droplet_res: dict[str, Any], storage_res: dict[str, Any], out_dir: Path) -> list[str]:
    """Write structured CSV datasets to results/task1/."""
    written = []

    # 1. representative_sets.csv
    rep_rows = []
    for item in scan_res["representative_sets"]:
        pm = item["params"]
        sat = item["saturation"]
        chk = item["constraints"]
        rep_rows.append({
            "name": item["name"],
            "M_eV": pm["M_eV"],
            "lam4_phys": pm["lam4_phys"],
            "Lambda_eV": pm["Lambda_eV"],
            "lam6": pm["lam6"],
            "kappa": pm["kappa"],
            "xi": sat["xi"],
            "rho_sat_over_Lambda2": chk["rho_sat_over_lam2"],
            "n_sat_m3": sat["n_sat_m3"],
            "rho_mass_eff_kg_m3": sat["rho_mass_eff_kg_m3"],
            "u_bind_J_m3": sat["u_bind_j_m3"],
            "e_bind_J_per_kg_rest": sat["e_bind_J_per_kg_rest"],
            "cs_m_s": sat["cs_m_s"],
            "K_sat_Pa": sat["K_sat_Pa"],
            "delta_surf_10_90_m": sat["delta_surf_10_90_m"],
            "sigma_surf_J_m2": sat["sigma_surf_J_m2"],
            "delta_m2_phi_exact_ev2": sat["delta_m2_phi_exact_ev2"],
            "P_max_10T_2eV": sat["P_max_10T_2eV"],
            "EM_transparent_90pct_10T": sat["EM_transparent_90pct_10T"],
            "R_grav_bulk_m": sat["R_grav_bulk_m"],
            "R_GR_0p2_m": sat["R_GR_0p2_m"],
            "T_evap_K": sat["T_evap_K"],
            "T_bec_K": sat["T_bec_K"],
            "core_valid": chk["core_valid"],
        })
    p_rep = out_dir / "representative_sets.csv"
    _write_csv(p_rep, list(rep_rows[0].keys()), rep_rows)
    written.append(str(p_rep))

    # 2. droplet_size_scaling.csv
    drop_rows = []
    for item in scan_res["representative_sets"]:
        for d in item["cm_to_km_droplets"]:
            drop_rows.append({"set_name": item["name"], **d})
    p_drop = out_dir / "droplet_size_scaling.csv"
    _write_csv(p_drop, list(drop_rows[0].keys()), drop_rows)
    written.append(str(p_drop))

    # 3. rel_vs_nr_sweep.csv
    xi_rows = scan_res["rel_vs_nr"]["xi_samples"]
    p_xi = out_dir / "rel_vs_nr_sweep.csv"
    _write_csv(p_xi, list(xi_rows[0].keys()), xi_rows)
    written.append(str(p_xi))

    # 4. qball_3d_branch.csv
    qb_rows = []
    for tag, qb in (("xi_0.5", droplet_res["qball_3d_xi0p5"]), ("xi_10", droplet_res["qball_3d_xi10"])):
        for pt in qb["branch"]:
            qb_rows.append({"branch": tag, **pt})
    p_qb = out_dir / "qball_3d_branch.csv"
    _write_csv(p_qb, list(qb_rows[0].keys()), qb_rows)
    written.append(str(p_qb))

    # 5. gpp_3d_branch.csv
    gpp_rows = droplet_res["gpp_3d_nr_branch"]["dimless_gpp_branch"]
    p_gpp = out_dir / "gpp_3d_branch.csv"
    _write_csv(p_gpp, list(gpp_rows[0].keys()), gpp_rows)
    written.append(str(p_gpp))

    # 6. storage_comparison.csv
    st_rows = []
    for rep in storage_res["storage_evaluation"]["representative_storage_metrics"]:
        comp = rep["compression_contained"].get("EFT_0p1_Lambda2") or {}
        st_rows.append({
            "name": rep["name"],
            "binding_J_per_kg": rep["binding_energy_J_per_kg"],
            "binding_J_per_m3": rep["binding_energy_J_per_m3"],
            "osc_10pct_J_per_kg": rep["collective_modes_R1m"]["osc_linear_10pct_J_per_kg"],
            "osc_10pct_J_per_m3": rep["collective_modes_R1m"]["osc_linear_10pct_J_per_m3"],
            "confined_comp_J_per_kg": comp.get("J_per_kg_rest", 0.0),
            "confined_comp_J_per_m3": comp.get("J_per_m3", 0.0),
            "reversible_self_contained_J_per_kg": rep["portal_accessibility"]["reversible_self_contained_J_per_kg"],
            "em_Pmax_10T_2eV": rep["portal_accessibility"]["em_conversion_Pmax_10T_2eV"],
        })
    p_st = out_dir / "storage_comparison.csv"
    _write_csv(p_st, list(st_rows[0].keys()), st_rows)
    written.append(str(p_st))

    return written


def main() -> None:
    out_dir = _REPO_ROOT / "results" / "task1"
    fig_dir = _REPO_ROOT / "results" / "figures" / "task1"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    baseline_checks = model_a_physics.cross_check_baselines()
    scan_res = parameter_scan.run_parameter_scan()
    droplet_res = droplet_and_eos.run_droplet_and_eos(scan_res["representative_sets"])
    storage_res = energy_storage.run_energy_storage(scan_res["representative_sets"])

    csv_files = export_csv_tables(scan_res, droplet_res, storage_res, out_dir)
    fig_files = plot_task1_figures(scan_res, droplet_res, storage_res, fig_dir)

    versions = {
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "scipy": importlib.metadata.version("scipy"),
        "matplotlib": importlib.metadata.version("matplotlib"),
    }
    (out_dir / "environment.txt").write_text(
        "\n".join(f"{k}=={v}" for k, v in versions.items()) + "\n",
        encoding="utf-8",
    )

    task1_dir = Path(__file__).resolve().parent
    scripts = ["__init__.py", "model_a_physics.py", "parameter_scan.py", "droplet_and_eos.py", "energy_storage.py", "run_task1.py"]
    scripts_sha = {s: hashlib.sha256((task1_dir / s).read_bytes()).hexdigest() for s in scripts}

    summary = {
        "date_local": "2026-12-03",
        "versions": versions,
        "scripts_sha256": scripts_sha,
        "baseline_cross_checks": baseline_checks,
        "r1_1_parameter_scan": {
            "domain_classification": scan_res["domain_classification"],
            "grid_2d_lam4_ratio_200_counts": scan_res["grid_2d_lam4_ratio_coarse"]["counts"],
            "grid_2d_lam4_ratio_400_counts": scan_res["grid_2d_lam4_ratio_fine"]["counts"],
            "convergence_lam4_ratio_max_abs_shift": scan_res["convergence_lam4_ratio_max_abs_shift"],
            "convergence_mass_kappa_shifts": scan_res["convergence_mass_kappa_shifts"],
            "rel_vs_nr_samples": scan_res["rel_vs_nr"]["xi_samples"],
            "representative_sets": scan_res["representative_sets"],
            "lam6_scaling_check": scan_res["walls_and_lam6"]["lam6_scaling_check"],
            "em_wall_note": scan_res["walls_and_lam6"]["em_wall_note"],
        },
        "r1_2_droplet_and_eos": {
            "eos_thermodynamic_checks": droplet_res["eos_thermodynamic_checks"],
            "interface_1d_xi0p5": droplet_res["interface_1d_xi0p5"],
            "interface_1d_xi10": droplet_res["interface_1d_xi10"],
            "interface_1d_xi100": droplet_res["interface_1d_xi100"],
            "interface_1d_xi10_2x_sigma_rel_diff": droplet_res["interface_1d_xi10_2x_sigma_rel_diff"],
            "qball_3d_xi0p5_min": droplet_res["qball_3d_xi0p5"]["Q_tilde_min_cusp"],
            "qball_3d_xi10_min": droplet_res["qball_3d_xi10"]["Q_tilde_min_cusp"],
            "gpp_3d_nr_N_min_dimless": droplet_res["gpp_3d_nr_branch"]["N_min_dimless_b0p25"],
            "gpp_3d_nr_grid_refinement": droplet_res["gpp_3d_nr_branch"]["grid_refinement_N35"],
            "physical_droplet_minima_and_phases": droplet_res["physical_droplet_minima_and_phases"],
            "phase_summary": droplet_res["phase_summary"],
        },
        "r1_3_r1_4_energy_storage": {
            "u1_conservation_and_breathing": {
                k: v for k, v in storage_res["u1_conservation_and_breathing"].items() if k not in ("times", "n_center_series")
            },
            "metastable_phase_fixed_q": storage_res["metastable_phase_fixed_q"],
            "storage_evaluation": storage_res["storage_evaluation"],
        },
        "generated_csv_files": csv_files,
        "generated_figure_files": fig_files,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Task 1 completed cleanly. Summary written to {out_dir / 'summary.json'}")
    print(f"Generated {len(csv_files)} CSV files and {len(fig_files)} PNG figures with zero glyph warnings.")


if __name__ == "__main__":
    main()
