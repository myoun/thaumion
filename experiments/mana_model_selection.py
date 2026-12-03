"""Unified Model Selection study runner for Thaumion mana models A, B, C, and D.

Runs Experiments 001 through 009, performs all cross-checks, writes results.json
and environment.txt, and generates four multi-panel comparison figures.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import matplotlib
import numpy as np

import mana_dynamics as dyn
import mana_equilibria as eq
import mana_potential as pot

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plot_potentials(exp001, out_dir):
    """Plot Experiment 001 potential matching and spatial range comparison."""
    x_grid = np.geomspace(0.01, 10.0, 60)
    f_eucl = [pot.two_phi_euclidean_shape(x) for x in x_grid]
    f_disp = [pot.two_phi_dispersion_shape(x) for x in x_grid]
    f_asymp = [pot.two_phi_large_x_asymptotic(x) for x in x_grid]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    axes[0].loglog(x_grid, f_disp, label="Kallen-Lehmann dispersion", linewidth=2.2)
    axes[0].loglog(x_grid[::4], f_eucl[::4], "o", markersize=4.5, label="Euclidean bubble integral")
    axes[0].loglog(x_grid[x_grid > 1.5], np.array(f_asymp)[x_grid > 1.5], "--", label=r"Asymptotic $\sqrt{\pi x}e^{-2x}$")
    axes[0].axhline(1.0, color="gray", linestyle=":", linewidth=1.0, label="Short-range limit F(0)=1")
    axes[0].set(
        xlabel=r"Dimensionless distance $x = m_\phi r$",
        ylabel=r"2-$\phi$ shape function $F(x)$",
        title="Exp 001: 2-phi portal shape verification",
        ylim=(1e-9, 3.0),
    )
    axes[0].legend(fontsize=8.5)

    curves = exp001["curves"]
    r_cm = np.array(curves["r_cm"])
    axes[1].loglog(r_cm, curves["V_gravity_rel_0p1cm"], label="Gravity ($1/r$)", linewidth=2.0)
    axes[1].loglog(r_cm, curves["V_yukawa_rel_0p1cm"], label=r"1-$\phi$ scalar Yukawa ($\lambda_\phi=1.97$ cm)", linewidth=2.0)
    axes[1].loglog(r_cm, curves["V_2phi_rel_0p1cm"], label=r"2-$\phi$ portal ($\lambda_{2\phi}=0.99$ cm)", linewidth=2.0)
    axes[1].axvline(exp001["lambda_phi_cm"], color="gray", linestyle="--", linewidth=1.0)
    axes[1].set(
        xlabel="Separation r [cm]",
        ylabel="Normalized |V(r) / V(0.1 cm)|",
        title=r"Macroscopic range attenuation ($m_\phi = 10^{-5}$ eV)",
        ylim=(1e-10, 5.0),
    )
    axes[1].legend(fontsize=8.5)
    fig.savefig(out_dir / "potential_comparison.png", dpi=170)
    plt.close(fig)


def _plot_dispersion_and_clumping(exp002, exp003, out_dir):
    """Plot Experiment 002 dispersion/growth and Experiment 003 2D clumping."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.2), constrained_layout=True)
    k_vals = np.array(exp002["curves"]["k"])
    for key, label in [
        ("A_low_density_growth", "Model A (n0=1.0 < spinodal)"),
        ("A_saturated_growth", "Model A (n0=3.75, saturated)"),
        ("B_attractive_growth", "Model B (n0=1.0, no gravity)"),
        ("C_attractive_gravity_growth", "Model C (n0=1.0, gravity)"),
    ]:
        axes[0, 0].plot(k_vals, exp002["curves"][key], label=label, linewidth=1.9)
    axes[0, 0].set(
        xlabel="Wavenumber k",
        ylabel=r"Linear growth rate $\mathrm{Im}(\omega)$",
        title="Exp 002: Bogoliubov-Jeans instability spectrum",
    )
    axes[0, 0].legend(fontsize=8.5)

    cases = exp003["cases"]
    axes[0, 1].semilogy(cases["model_A"]["times"], np.array(cases["model_A"]["n_max"]) / 1.0, label="Model A (saturates)", linewidth=2.0)
    axes[0, 1].semilogy(cases["model_B"]["times"], np.array(cases["model_B"]["n_max"]) / 1.0, "--", label="Model B (blow-up)", linewidth=2.0)
    axes[0, 1].semilogy(cases["model_C_supercritical"]["times"], np.array(cases["model_C_supercritical"]["n_max"]) / 1.0, ":", label="Model C high-n0 (blow-up)", linewidth=2.0)
    axes[0, 1].semilogy(cases["model_C_subcritical"]["times"], np.array(cases["model_C_subcritical"]["n_max"]) / 0.015, label="Model C subcritical (bound)", linewidth=2.0)
    axes[0, 1].set(
        xlabel="Dimensionless time t",
        ylabel=r"Peak density ratio $\max n(t) / n_0$",
        title="Exp 003: 2D clumping from random density fluctuations",
    )
    axes[0, 1].legend(fontsize=8.2)

    snaps = exp003["snapshots"]
    im_a = axes[1, 0].imshow(np.log10(np.maximum(snaps["model_A_final"], 1e-4)), origin="lower", extent=[0, 24, 0, 24], cmap="inferno")
    axes[1, 0].set(xlabel="x", ylabel="y", title="Model A final log10(n): stable droplets")
    fig.colorbar(im_a, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im_c = axes[1, 1].imshow(np.log10(np.maximum(np.array(snaps["model_C_sub_final"]) / 0.015, 1e-4)), origin="lower", extent=[0, 24, 0, 24], cmap="viridis")
    axes[1, 1].set(xlabel="x", ylabel="y", title="Model C subcritical log10(n/n0): bound lump")
    fig.colorbar(im_c, ax=axes[1, 1], fraction=0.046, pad=0.04)

    fig.savefig(out_dir / "dispersion_and_clumping.png", dpi=170)
    plt.close(fig)


def _plot_equilibria(exp004_005, out_dir):
    """Plot Experiments 004 & 005 equilibria, critical mass, and 3D stability."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.2), constrained_layout=True)
    land = exp004_005["gaussian_landscape"]
    r_vals = np.array(land["R"])
    axes[0, 0].plot(r_vals, land["E_A_N40"], label="Model A (N=20, sat. minimum)", linewidth=2.0)
    axes[0, 0].plot(r_vals, land["E_D_N40"], "--", label="Model D LHY (N=20, quantum sat.)", linewidth=2.0)
    axes[0, 0].plot(r_vals, land["E_B_N20"], ":", label="Model B (N=20, unstable saddle)", linewidth=2.0)
    axes[0, 0].plot(r_vals, land["E_C_sub"], label="Model C subcritical (0.7 N_max)", linewidth=2.0)
    axes[0, 0].plot(r_vals, land["E_C_sup"], "-.", label="Model C supercritical (1.15 N_max)", linewidth=2.0)
    axes[0, 0].axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    axes[0, 0].set(xlabel="Gaussian radius R", ylabel="Total energy E(R)", title="Exp 004: Energy landscape comparison", ylim=(-30.0, 20.0))
    axes[0, 0].legend(fontsize=8.0)

    c_br = exp004_005["model_C_branch"]
    a_br = exp004_005["model_A_branch"]
    d_br = exp004_005["model_D_LHY_branch"]
    axes[0, 1].plot([x["N"] for x in c_br], [x["n_center"] for x in c_br], "o-", label="Model C (PDE)", linewidth=2.0)
    axes[0, 1].plot([x["N"] for x in a_br], [x["n_center"] for x in a_br], "s-", label="Model A (PDE)", linewidth=2.0)
    axes[0, 1].plot([x["N"] for x in d_br], [x["n_center"] for x in d_br], "^--", label="Model D LHY (PDE)", linewidth=2.0)
    axes[0, 1].axvline(exp004_005["model_C_critical"]["N_max_PDE"], color="tab:blue", linestyle="--", alpha=0.7, label=f"N_max^(C) = {exp004_005['model_C_critical']['N_max_PDE']:.2f}")
    axes[0, 1].axhline(exp004_005["model_A_saturation_density"], color="tab:orange", linestyle=":", alpha=0.8, label=f"n_sat^(A) = {exp004_005['model_A_saturation_density']:.2f}")
    axes[0, 1].set(xlabel="Particle number N", ylabel="Central density n(0)", title="Exp 005: Saturation vs critical collapse")
    axes[0, 1].legend(fontsize=8.0)

    axes[1, 0].plot([x["N"] for x in c_br], [x["R_90"] for x in c_br], "o-", label="Model C", linewidth=2.0)
    axes[1, 0].plot([x["N"] for x in a_br], [x["R_90"] for x in a_br], "s-", label="Model A", linewidth=2.0)
    axes[1, 0].plot([x["N"] for x in d_br], [x["R_90"] for x in d_br], "^--", label="Model D (LHY)", linewidth=2.0)
    axes[1, 0].set(xlabel="Particle number N", ylabel=r"90%-mass radius $R_{90}$", title="Exp 004/005: Equilibrium radius vs mass")
    axes[1, 0].legend(fontsize=8.5)

    rt = exp004_005["realtime_perturbation"]
    axes[1, 1].semilogy(rt["model_B_townes"]["times"], rt["model_B_townes"]["n_center_over_initial"], "--", label="Model B Townes (collapses)", linewidth=2.0)
    axes[1, 1].semilogy(rt["model_C_subcritical"]["times"], rt["model_C_subcritical"]["n_center_over_initial"], label="Model C 0.7 N_max (stable)", linewidth=2.0)
    axes[1, 1].semilogy(rt["model_A_supercritical"]["times"], rt["model_A_supercritical"]["n_center_over_initial"], label="Model A 2.0 N_max^(C) (stable)", linewidth=2.0)
    axes[1, 1].set(xlabel="Real time t", ylabel="n(0, t) / n(0, 0)", title="Exp 004: 3D perturbation test (2% compression)")
    axes[1, 1].legend(fontsize=8.5)

    fig.savefig(out_dir / "equilibria_and_critical_mass.png", dpi=170)
    plt.close(fig)


def _plot_conversion_and_accumulation(exp006, exp007, exp008, exp009, out_dir):
    """Plot Experiments 006, 007, 008, and 009 in a 2x3 figure."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.0), constrained_layout=True)

    p6 = exp006["parametric"]
    t6 = exp006["tachyonic"]
    axes[0, 0].semilogy(t6["times"], np.array(t6["E_phi"]) / t6["E_phi_initial"], label="Tachyonic burst (kappa < 0)", linewidth=2.0)
    axes[0, 0].semilogy(p6["times"], np.array(p6["E_phi"]) / p6["E_phi_initial"], label="Parametric resonance (kappa > 0)", linewidth=2.0)
    axes[0, 0].axhline(1.0, color="gray", linestyle="--", label="Control (kappa = 0)")
    axes[0, 0].set(xlabel="Time t", ylabel=r"$E_\phi(t) / E_\phi(0)$", title="Exp 006: Mana-to-phi energy release")
    axes[0, 0].legend(fontsize=8.0)

    for entry in exp007["real_scalar_annihilation"]:
        ks = [r["kappa"] for r in entry["rows"]]
        taus = [r["tau_half_s"] for r in entry["rows"]]
        axes[0, 1].loglog(ks, taus, label=f"Real mana M = {entry['M_eV']:.0e} eV", linewidth=2.0)
    axes[0, 1].axhline(3.15576e7, color="gray", linestyle=":", label="1 year")
    axes[0, 1].set(xlabel=r"Portal coupling $|\kappa|$", ylabel=r"Half-life $\tau_{1/2}$ [s] at 1 kg/m$^3$", title="Exp 007a: Real scalar decay vs U(1)=inf")
    axes[0, 1].legend(fontsize=8.0)

    wkb = exp007["model_C_WKB_barrier"]
    axes[0, 2].plot([r["N_over_Nmax"] for r in wkb], [r["WKB_action_dimless"] for r in wkb], "o-", linewidth=2.0)
    axes[0, 2].set(xlabel=r"$N / N_{\max}^{(C)}$", ylabel=r"Dimensionless WKB action $S_E$", title="Exp 007b: Model C tunneling barrier")

    c8 = exp008["model_C_critical_suppression"]
    axes[1, 0].plot([r["alpha_ext"] for r in c8], [r["N_max_C"] for r in c8], "o-", linewidth=2.0)
    axes[1, 0].set(xlabel=r"External gravity strength $\alpha_{\mathrm{ext}}$", ylabel=r"Critical mass $N_{\max}^{(C)}$", title="Exp 008a: Matter-induced C collapse threshold")

    a8 = exp008["model_A_N24"]
    ax_a = axes[1, 1]
    l1 = ax_a.plot([r["alpha_ext"] for r in a8], [r["n_center"] for r in a8], "s-", color="tab:orange", label="Central density n(0)", linewidth=2.0)
    ax_a.set(xlabel=r"External gravity strength $\alpha_{\mathrm{ext}}$", ylabel="Central density n(0)", title="Exp 008b: Model A accumulation near matter")
    ax_a2 = ax_a.twinx()
    l2 = ax_a2.plot([r["alpha_ext"] for r in a8], [r["E_tot"] for r in a8], "^--", color="tab:green", label="Total energy E_tot", linewidth=2.0)
    ax_a2.set_ylabel("Total energy E_tot")
    lines = l1 + l2
    ax_a.legend(lines, [l.get_label() for l in lines], fontsize=8.0, loc="center right")

    c9 = exp009["curves"]
    axes[1, 2].semilogx(c9["delta_m2_eV2"], np.array(c9["max_conversion_10T"]) * 100.0, linewidth=2.2)
    axes[1, 2].axhline(90.0, color="gray", linestyle="--", linewidth=1.0)
    axes[1, 2].axvline(exp009["positive_kappa_conversion_window"]["delta_m2_90pct_cutoff_eV2"], color="tab:red", linestyle=":", linewidth=1.4, label=r"90% cutoff $\Delta m_\phi^2$")
    axes[1, 2].set(
        xlabel=r"In-medium mass shift $\Delta m_\phi^2 = \kappa n / (2M)$ [eV$^2$]",
        ylabel=r"Max 10 T $\gamma\leftrightarrow\phi$ conversion [%]",
        title="Exp 009: EM conversion compatibility window",
    )
    axes[1, 2].legend(fontsize=8.0)

    fig.savefig(out_dir / "conversion_and_accumulation.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    exp001 = pot.run_exp001_potentials()
    exp002 = eq.run_exp002_linear_stability()
    exp003 = dyn.run_exp003_natural_clumping()
    exp004_005 = eq.run_exp004_005_equilibria()
    exp006 = dyn.run_exp006_mana_to_phi_conversion()
    exp007 = dyn.run_exp007_lifetimes(exp004_005["model_C_critical"]["N_max_gaussian"])
    exp008 = eq.run_exp008_ordinary_matter_accumulation(exp004_005["model_C_critical"]["N_max_PDE"])
    exp009 = pot.run_exp009_compatibility(exp006["summary"])

    _plot_potentials(exp001, args.output)
    _plot_dispersion_and_clumping(exp002, exp003, args.output)
    _plot_equilibria(exp004_005, args.output)
    _plot_conversion_and_accumulation(exp006, exp007, exp008, exp009, args.output)

    exp_dir = Path(__file__).resolve().parent
    scripts = [
        "matter_stability.py",
        "conversion_scales.py",
        "mana_potential.py",
        "mana_equilibria.py",
        "mana_dynamics.py",
        "mana_model_selection.py",
    ]
    versions = {
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "scipy": importlib.metadata.version("scipy"),
        "matplotlib": importlib.metadata.version("matplotlib"),
    }
    (args.output / "environment.txt").write_text(
        "\n".join(f"{k}=={v}" for k, v in versions.items()) + "\n", encoding="utf-8"
    )

    compact_results = {
        "date_local": "2026-12-03",
        "scripts_sha256": {name: _sha256_file(exp_dir / name) for name in scripts},
        "versions": versions,
        "exp001": {k: v for k, v in exp001.items() if k != "curves"},
        "exp002": {"cases": exp002["cases"]},
        "exp003": {
            "linear_growth_check": exp003["linear_growth_check"],
            "model_A_dt_convergence_rel_diff": exp003["model_A_dt_convergence_rel_diff"],
            "cases_summary": {
                name: {
                    "blowup": c["blowup"],
                    "final_n_max": c["n_max"][-1],
                    "final_contrast": c["contrast"][-1],
                    "norm_drift": c["norm_drift"],
                    "energy_drift": c["energy_drift"],
                }
                for name, c in exp003["cases"].items()
            },
        },
        "exp004_005": {k: v for k, v in exp004_005.items() if k != "gaussian_landscape"},
        "exp006": {"control_delta_E_phi_rel": exp006["control_delta_E_phi_rel"], "summary": exp006["summary"]},
        "exp007": {
            "decay_ode_error": exp007["decay_ode_error"],
            "U1_complex_passive_lifetime": exp007["U1_complex_passive_lifetime"],
            "model_C_WKB_barrier": exp007["model_C_WKB_barrier"],
            "real_scalar_samples": [
                {"M_eV": e["M_eV"], "at_kappa_1e_12": next(r for r in e["rows"] if r["kappa"] >= 1e-12)}
                for e in exp007["real_scalar_annihilation"]
            ],
        },
        "exp008": exp008,
        "exp009": {k: v for k, v in exp009.items() if k != "curves"},
    }
    (args.output / "results.json").write_text(json.dumps(compact_results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(compact_results, indent=2))


if __name__ == "__main__":
    main()
