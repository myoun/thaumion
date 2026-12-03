"""Study 2 & Unified Runner: Sextic viability, causality, UV completion, and
design-condition verification for Thaumion Model A.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import minimize_scalar

import mana_potential as pot
import model_a_eft_matching as eft

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EV_TO_KG = 1.78266192e-36
EV_TO_J = 1.602176634e-19
HBARC_EV_M = 1.973269804e-7
LIGHT_SPEED = 299792458.0
G_NEWTON = 6.67430e-11
DELTA_M2_90_EV2 = 5.111433483440165e-8


def audit_vacuum_causality_and_unitarity():
    """Verify vacuum phases, finite-difference sound speed, and 2D EFT validity map."""
    mass = 1.0
    lam4 = 0.2
    phase_rows = []
    for xi_val in (0.12, 0.21, 0.50, 2.0, 100.0):
        c6_val = xi_val * (lam4 ** 2) / (mass ** 2)
        rho_grid = np.linspace(0.0, 2.5 * lam4 / c6_val, 3000)
        eos = eft.exact_relativistic_eos(rho_grid, mass, lam4, c6_val)
        v_min = float(np.min(eos["V_rel"]))
        dv_min = float(np.min(eos["dV_drho"]))
        if xi_val < 3.0 / 16.0:
            assert v_min < 0.0
            phase = "false_vacuum"
        elif xi_val < 0.25:
            assert v_min >= 0.0 and dv_min < 0.0
            phase = "global_stable_with_local_minimum"
        else:
            assert v_min >= 0.0 and dv_min > 0.0
            phase = "strictly_monotonic_stable"
        phase_rows.append({"xi": xi_val, "min_V_rel": v_min, "min_dV_drho": dv_min, "phase": phase})

    # Finite-difference sound speed verification c_s^2 = dP / du
    max_cs2_err = 0.0
    causality_rows = []
    for xi_val in (0.3, 1.0, 10.0, 100.0):
        c6_val = xi_val * (lam4 ** 2) / (mass ** 2)
        rho_sat = 0.75 * lam4 / c6_val
        for mult in (1.0, 2.0, 10.0, 100.0):
            rho0 = mult * rho_sat
            eps = 1e-5 * rho0
            e_plus = eft.exact_relativistic_eos(rho0 + eps, mass, lam4, c6_val)
            e_minus = eft.exact_relativistic_eos(rho0 - eps, mass, lam4, c6_val)
            e_mid = eft.exact_relativistic_eos(rho0, mass, lam4, c6_val)
            cs2_fd = float((e_plus["pressure"] - e_minus["pressure"]) / (e_plus["u_rel"] - e_minus["u_rel"]))
            cs2_ana = float(e_mid["cs2"])
            rel_err = abs(cs2_fd - cs2_ana) / max(abs(cs2_ana), 1e-12)
            max_cs2_err = max(max_cs2_err, rel_err)
            assert rel_err < 1e-7
            assert 0.0 < cs2_ana < 1.0
            if mult in (1.0, 100.0):
                causality_rows.append({"xi": xi_val, "rho_over_rho_sat": mult, "cs2": cs2_ana, "fd_rel_err": rel_err})

    # 2D EFT validity/exclusion map over (lam4, Lambda/M) at lam6 = 1.0
    lam6 = 1.0
    lam4_grid = np.geomspace(1e-6, 15.0, 240)
    lam_ratio_grid = np.geomspace(1.5, 1e4, 240)
    l4_mesh, lr_mesh = np.meshgrid(lam4_grid, lam_ratio_grid, indexing="ij")
    xi_mesh = lam6 / ((l4_mesh ** 2) * (lr_mesh ** 2))
    rho_sat_over_lam2 = 0.75 * l4_mesh / lam6
    delta_l4_log = (3.0 * lam6 / (8.0 * (np.pi ** 2))) * np.log(lr_mesh ** 2) / (lr_mesh ** 2)

    # Classification codes:
    # 5: Valid NR EFT (xi >= 10), 4: Valid relativistic Q-ball EFT (3/16 <= xi < 10)
    # 3: Radiative fine-tuning (delta_l4_log > lam4), 2: EFT expansion breakdown (rho_sat/Lam^2 > 0.1)
    # 1: False vacuum (xi < 3/16), 0: Non-perturbative (lam4 > 4*pi)
    status_grid = np.full(l4_mesh.shape, 5, dtype=int)
    status_grid[xi_mesh < 10.0] = 4
    status_grid[delta_l4_log > l4_mesh] = 3
    status_grid[rho_sat_over_lam2 > 0.1] = 2
    status_grid[xi_mesh < 3.0 / 16.0] = 1
    status_grid[l4_mesh > 4.0 * np.pi] = 0

    return {
        "vacuum_phases": phase_rows,
        "max_cs2_fd_vs_analytic_rel_error": float(max_cs2_err),
        "causality_samples": causality_rows,
        "map_counts": {
            "total_points": int(status_grid.size),
            "valid_NR_EFT": int(np.sum(status_grid == 5)),
            "valid_Qball_EFT": int(np.sum(status_grid == 4)),
            "radiative_finetuned": int(np.sum(status_grid == 3)),
            "eft_breakdown": int(np.sum(status_grid == 2)),
            "false_vacuum": int(np.sum(status_grid == 1)),
            "non_perturbative": int(np.sum(status_grid == 0)),
        },
        "curves": {
            "lam4_grid": lam4_grid.tolist(),
            "lam_ratio_grid": lam_ratio_grid.tolist(),
            "status_grid": status_grid.tolist(),
        },
    }


def verify_heavy_scalar_uv_completion():
    """Verify renormalizable heavy-scalar UV completion V_UV(S, rho) >= 0."""
    mass = 1.0
    m_s = 10.0 * mass
    g_s = 1.0
    lam4_rep = 0.036
    lam4_net = 4.0 * (mass ** 2) * (g_s ** 2) / (m_s ** 2) - lam4_rep  # 0.004
    c6 = 12.0 * (mass ** 2) * (g_s ** 4) / (m_s ** 4)  # 0.0012
    xi_uv = c6 * (mass ** 2) / (lam4_net ** 2)  # 75.0

    def v_uv_eff(rho):
        return ((mass ** 2) * (m_s ** 2) * rho) / (m_s ** 2 + 2.0 * (g_s ** 2) * rho) + 0.5 * lam4_rep * (rho ** 2)

    def dv_uv_eff(rho):
        return (mass ** 2) * (m_s ** 4) / ((m_s ** 2 + 2.0 * (g_s ** 2) * rho) ** 2) + lam4_rep * rho

    def d2v_uv_eff(rho):
        return -4.0 * (mass ** 2) * (g_s ** 2) * (m_s ** 4) / ((m_s ** 2 + 2.0 * (g_s ** 2) * rho) ** 3) + lam4_rep

    rho_grid = np.linspace(0.01, 6.0, 300)
    v_uv_over_rho = v_uv_eff(rho_grid) / rho_grid - mass ** 2
    v_eft_over_rho = -0.5 * lam4_net * rho_grid + (c6 / 3.0) * (rho_grid ** 2)

    res_uv = minimize_scalar(lambda r: v_uv_eff(r) / r, bounds=(0.1, 10.0), method="bounded")
    rho_sat_uv = float(res_uv.x)
    rho_sat_eft = float(0.75 * lam4_net / c6)
    rho_diff_rel = abs(rho_sat_uv - rho_sat_eft) / rho_sat_uv

    # Verify global positivity and causality above saturation for UV potential
    rho_test = np.linspace(rho_sat_uv, 50.0, 200)
    assert np.all(v_uv_eff(rho_test) > 0.0)
    assert np.all(dv_uv_eff(rho_test) > 0.0)
    cs2_uv = (rho_test * d2v_uv_eff(rho_test)) / (2.0 * dv_uv_eff(rho_test) + rho_test * d2v_uv_eff(rho_test))
    assert np.all((cs2_uv > 0.0) & (cs2_uv < 1.0))

    return {
        "M_S_over_M": float(m_s),
        "g_S": g_s,
        "lam4_rep": lam4_rep,
        "lam4_net": float(lam4_net),
        "c6_M2": float(c6),
        "xi_UV": float(xi_uv),
        "rho_sat_UV": rho_sat_uv,
        "rho_sat_EFT": rho_sat_eft,
        "rho_sat_rel_diff": float(rho_diff_rel),
        "max_cs2_UV_above_sat": float(np.max(cs2_uv)),
        "curves": {
            "rho": rho_grid.tolist(),
            "V_UV_over_rho_minus_M2": v_uv_over_rho.tolist(),
            "V_EFT_over_rho_minus_M2": v_eft_over_rho.tolist(),
        },
    }


def audit_design_conditions_and_storage():
    """Map representative valid Model A benchmarks to SI storage and conversion limits."""
    # Hold lam4 = 1e-2, lam6 = 1.0, Lambda = 10*M => xi = 100.0, rho_sat / Lambda^2 = 0.0075
    lam4 = 1e-2
    lam6 = 1.0
    lam_over_m = 10.0
    xi_val = lam6 / ((lam4 ** 2) * (lam_over_m ** 2))  # 100.0
    e_bind_over_m = 1.0 - np.sqrt(1.0 - 3.0 / (16.0 * xi_val))
    specific_energy_j_per_kg = e_bind_over_m * (LIGHT_SPEED ** 2)

    benchmarks = []
    for m_ev in (1.0, 1e-3, 1e-5):
        lam_ev = lam_over_m * m_ev
        c6_ev_m2 = lam6 / (lam_ev ** 2)
        a_tree_ev_m2 = lam4 / (8.0 * (m_ev ** 2))
        b_eff_ev_m5 = (c6_ev_m2 / (24.0 * (m_ev ** 3))) * (1.0 - 0.75 / xi_val)
        n_sat_ev3 = (1.5 * lam4 * m_ev / c6_ev_m2) * np.sqrt(1.0 - 3.0 / (16.0 * xi_val))
        n_sat_m3 = n_sat_ev3 / (HBARC_EV_M ** 3)
        rho_mass_kg_m3 = n_sat_m3 * (m_ev * EV_TO_KG)
        u_bind_j_m3 = n_sat_m3 * (e_bind_over_m * m_ev * EV_TO_J)
        kappa_max_90 = 2.0 * m_ev * DELTA_M2_90_EV2 / n_sat_ev3
        delta_c6_phi = (kappa_max_90 ** 3) / (64.0 * (np.pi ** 2) * (pot.MASS_PHI_EV ** 2))
        # GR Schwarzschild ceiling (2GM / Rc^2 = 0.2) for uniform sphere of density rho_mass_kg_m3
        r_gr_m = np.sqrt(0.3 * (LIGHT_SPEED ** 2) / (4.0 * np.pi * G_NEWTON * rho_mass_kg_m3))
        m_gr_kg = (4.0 * np.pi / 3.0) * (r_gr_m ** 3) * rho_mass_kg_m3
        benchmarks.append({
            "M_eV": m_ev,
            "Lambda_eV": lam_ev,
            "a_tree_eV_m2": float(a_tree_ev_m2),
            "b_eff_eV_m5": float(b_eff_ev_m5),
            "n_sat_m3": float(n_sat_m3),
            "rho_mass_sat_kg_m3": float(rho_mass_kg_m3),
            "u_bind_J_m3": float(u_bind_j_m3),
            "kappa_max_90pct_EM": float(kappa_max_90),
            "delta_c6_phi_over_c6": float(delta_c6_phi / c6_ev_m2),
            "R_GR_ceiling_m": float(r_gr_m),
            "M_GR_ceiling_kg": float(m_gr_kg),
        })

    m_scan = np.geomspace(1e-6, 10.0, 120)
    rho_scan = ((1.5 * lam4 * m_scan * ((lam_over_m * m_scan) ** 2)) * np.sqrt(1.0 - 3.0 / (16.0 * xi_val))) / (HBARC_EV_M ** 3) * (m_scan * EV_TO_KG)
    kmax_scan = 2.0 * m_scan * DELTA_M2_90_EV2 / ((1.5 * lam4 * m_scan * ((lam_over_m * m_scan) ** 2)) * np.sqrt(1.0 - 3.0 / (16.0 * xi_val)))

    return {
        "xi": float(xi_val),
        "e_bind_over_M": float(e_bind_over_m),
        "specific_binding_energy_J_per_kg": float(specific_energy_j_per_kg),
        "comparison_J_per_kg": {
            "li_ion_battery": 1e6,
            "hydrocarbon_fuel": 4.5e7,
            "uranium_fission": 8e13,
        },
        "benchmarks": benchmarks,
        "curves": {
            "M_eV": m_scan.tolist(),
            "rho_mass_kg_m3": rho_scan.tolist(),
            "kappa_max_90": kmax_scan.tolist(),
        },
    }


def _plot_eft_matching(r_rel, r_2phi, r_core, out_dir):
    """Plot Study 1: 2-phi matching, contact range error, Born shift, and core LHY."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.2), constrained_layout=True)

    q_grid = np.geomspace(0.05, 6.0, 80)
    axes[0, 0].plot(q_grid, eft.two_phi_form_factor_b_diff(q_grid), label=r"Analytic $B_{\mathrm{diff}}(q/m_\phi)$", linewidth=2.2)
    pts = r_2phi["fourier_match_samples"]
    axes[0, 0].plot([p["q_over_m_phi"] for p in pts], [p["FT_V2phi"] for p in pts], "o", markersize=6.0, label="Subtracted 3D FT of V_2phi(r)")
    axes[0, 0].set(xlabel=r"Momentum ratio $q / m_\phi$", ylabel="Form factor", title="Study 1a: 2-phi amplitude vs coordinate potential")
    axes[0, 0].legend(fontsize=8.5)

    cc = r_2phi["curves"]
    for ratio in (0.1, 1.0, 10.0):
        axes[0, 1].loglog(cc["r_cm"], cc[f"ratio_{ratio:g}"], label=rf"$\kappa^2 / \lambda_{{4,\mathrm{{phys}}}} = {ratio:g}$", linewidth=2.0)
    axes[0, 1].axvline(r_2phi["lambda_phi_cm"], color="gray", linestyle="--", label=r"$\lambda_\phi = 1.97$ cm")
    axes[0, 1].axhline(0.01, color="black", linestyle=":", label="1% contact error")
    axes[0, 1].set(xlabel="Separation R [cm]", ylabel="Fractional deviation from contact", title="Study 1b: Contact-interaction validity range", ylim=(1e-6, 1.0))
    axes[0, 1].legend(fontsize=8.0)

    cr = r_rel["curves"]
    axes[1, 0].semilogx(cr["xi"], cr["b_eff_over_b_naive"], label=r"$b_{\mathrm{eff}} / b_{\mathrm{naive}} = 1 - 3/(4\xi)$", linewidth=2.0)
    axes[1, 0].semilogx(cr["xi"], cr["n_sat_exact_over_naive"], "--", label=r"$n_{\mathrm{sat}}^{\mathrm{exact}} / n_{\mathrm{sat}}^{\mathrm{NR}}$", linewidth=2.0)
    axes[1, 0].semilogx(cr["xi"], cr["e_bind_exact_over_naive"], ":", label=r"$e_{\mathrm{bind}}^{\mathrm{exact}} / e_{\mathrm{bind}}^{\mathrm{NR}}$", linewidth=2.2)
    axes[1, 0].axvline(10.0, color="gray", linestyle="--", label=r"NR threshold $\xi=10$")
    axes[1, 0].set(xlabel=r"Dimensionless parameter $\xi = c_6 M^2 / \lambda_4^2$", ylabel="Ratio to naive NR", title="Study 1c: Relativistic Born shift & saturation", ylim=(0.0, 2.2))
    axes[1, 0].legend(fontsize=8.0)

    ck = r_core["curves"]
    for lam4 in (1e-3, 1e-2, 1e-1, 1.0):
        axes[1, 1].loglog(ck["xi"], ck[f"delta_lam4_{lam4:g}"], label=rf"$\lambda_4 = {lam4:g}$", linewidth=2.0)
    axes[1, 1].axhline(0.01, color="gray", linestyle=":", label="1% quantum correction")
    axes[1, 1].set(xlabel=r"$\xi = c_6 M^2 / \lambda_4^2$", ylabel=r"Core 1-loop LHY shift $\delta_{\mathrm{LHY}}^{\mathrm{core}}$", title="Study 1d: Core quantum correction stability")
    axes[1, 1].legend(fontsize=8.0)

    fig.savefig(out_dir / "eft_matching_and_range.png", dpi=170)
    plt.close(fig)


def _plot_sextic_and_causality(r_vac, r_uv, r_stor, out_dir):
    """Plot Study 2: vacuum phases, causality, UV completion, and specific energy."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.2), constrained_layout=True)

    rho_dim = np.linspace(0.0, 3.0, 250)
    for xi_val in (0.14, 0.21, 0.50, 2.0):
        # Plot V_rel / (lam4^2 / c6) shifted to scale clearly: V/(lam4 * M^2 / c6) = M^2*rho... wait:
        # Use M=1, lam4=1.2 => c6 = xi * lam4^2
        eos = eft.exact_relativistic_eos(rho_dim, 1.0, 1.2, xi_val * (1.2 ** 2))
        axes[0, 0].plot(rho_dim, eos["V_rel"], label=rf"$\xi = {xi_val:g}$", linewidth=2.0)
    axes[0, 0].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[0, 0].set(xlabel=r"Field square $\rho = |\psi|^2$ (M=1, $\lambda_4=1.2$)", ylabel=r"$V_{\mathrm{rel}}(\rho)$", title="Study 2a: Global vacuum stability vs false vacuum", ylim=(-0.6, 1.2))
    axes[0, 0].legend(fontsize=8.5)

    mults = np.geomspace(1.0, 100.0, 150)
    for xi_val in (0.3, 1.0, 10.0, 100.0):
        c6_v = xi_val * (0.2 ** 2)
        eos_c = eft.exact_relativistic_eos(mults * (0.75 * 0.2 / c6_v), 1.0, 0.2, c6_v)
        axes[0, 1].semilogx(mults, eos_c["cs2"], label=rf"$\xi = {xi_val:g}$", linewidth=2.0)
    axes[0, 1].axhline(1.0, color="tab:red", linestyle="--", label="Speed of light ($c_s^2=1$)")
    axes[0, 1].axhline(0.5, color="gray", linestyle=":", label="Asymptotic $c_s^2=1/2$")
    axes[0, 1].set(xlabel=r"$\rho / \rho_{\mathrm{sat}}$", ylabel=r"Sound speed squared $c_s^2$", title="Study 2b: Relativistic causality above saturation", ylim=(0.0, 1.1))
    axes[0, 1].legend(fontsize=8.0)

    c_uv = r_uv["curves"]
    axes[1, 0].plot(c_uv["rho"], c_uv["V_UV_over_rho_minus_M2"], label="Renormalizable heavy-scalar UV", linewidth=2.2)
    axes[1, 0].plot(c_uv["rho"], c_uv["V_EFT_over_rho_minus_M2"], "--", label=r"Model A $|\psi|^4+|\psi|^6$ EFT ($\xi=75$)", linewidth=2.0)
    axes[1, 0].set(xlabel=r"$\rho = |\psi|^2 / M^2$", ylabel=r"$V_{\mathrm{eff}}(\rho)/\rho - M^2$", title="Study 2c: Heavy-scalar UV completion match")
    axes[1, 0].legend(fontsize=8.5)

    xi_s = np.geomspace(1.0, 1e4, 150)
    spec_e = (1.0 - np.sqrt(1.0 - 3.0 / (16.0 * xi_s))) * (LIGHT_SPEED ** 2)
    axes[1, 1].loglog(xi_s, spec_e, label="Model A specific binding energy", linewidth=2.2)
    axes[1, 1].axhline(8e13, color="tab:red", linestyle="--", label=r"Nuclear fission ($8\times 10^{13}$ J/kg)")
    axes[1, 1].axhline(4.5e7, color="tab:orange", linestyle=":", label=r"Chemical fuel ($4.5\times 10^7$ J/kg)")
    axes[1, 1].axhline(1e6, color="gray", linestyle="-.", label=r"Li-ion battery ($10^6$ J/kg)")
    axes[1, 1].set(xlabel=r"$\xi = c_6 M^2 / \lambda_4^2$", ylabel="Specific binding energy [J/kg]", title="Design check: Energy-per-mass storage advantage")
    axes[1, 1].legend(fontsize=8.0)

    fig.savefig(out_dir / "sextic_phases_and_causality.png", dpi=170)
    plt.close(fig)


def _plot_validity_map(r_vac, r_stor, out_dir):
    """Plot 2D EFT validity/exclusion map and physical mass-density / kappa window."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)

    cm = r_vac["curves"]
    l4 = np.array(cm["lam4_grid"])
    lr = np.array(cm["lam_ratio_grid"])
    stat = np.array(cm["status_grid"])
    cmap = matplotlib.colors.ListedColormap(["#404040", "#d62728", "#ff7f0e", "#9467bd", "#1f77b4", "#2ca02c"])
    axes[0].pcolormesh(l4, lr, stat.T, cmap=cmap, vmin=-0.5, vmax=5.5, shading="auto", alpha=0.82)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    # Overlay boundary curves
    axes[0].plot(l4, 1.0 / (np.sqrt(3.0 / 16.0) * l4), "k--", linewidth=1.6, label=r"False vacuum $\xi=3/16$")
    axes[0].plot(l4, 1.0 / (np.sqrt(10.0) * l4), "k:", linewidth=1.6, label=r"NR boundary $\xi=10$")
    axes[0].axvline(2.0 / 15.0, color="white", linestyle="-.", linewidth=1.5, label=r"EFT cutoff $\rho_{\mathrm{sat}}/\Lambda^2=0.1$")
    axes[0].set(
        xlabel=r"Attractive coupling $\lambda_4$",
        ylabel=r"Cutoff ratio $\Lambda / M$ ($\lambda_6 = 1$)",
        title="Model A EFT validity map (green=NR, blue=Q-ball)",
        xlim=(1e-6, 15.0),
        ylim=(1.5, 1e4),
    )
    axes[0].legend(fontsize=8.0, loc="lower left")

    cs = r_stor["curves"]
    ax_r = axes[1]
    l1 = ax_r.loglog(cs["M_eV"], cs["rho_mass_kg_m3"], color="tab:green", linewidth=2.2, label=r"Sat. mass density $\rho_{\mathrm{sat}}$ [kg/m$^3$]")
    ax_r.set(xlabel="Mana particle mass M [eV]", ylabel=r"Saturated mass density [kg/m$^3$]", title=r"Physical scale & EM window ($\xi=100, \Lambda=10M$)")
    ax_r2 = ax_r.twinx()
    l2 = ax_r2.loglog(cs["M_eV"], cs["kappa_max_90"], "--", color="tab:blue", linewidth=2.2, label=r"Max portal $\kappa_{\max}$ (90% 10 T EM)")
    ax_r2.set_ylabel(r"Max portal $\kappa_{\max}$")
    lines = l1 + l2
    ax_r.legend(lines, [l.get_label() for l in lines], fontsize=8.0, loc="upper left")

    fig.savefig(out_dir / "eft_validity_map.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    r_rel = eft.verify_relativistic_nr_matching()
    r_2phi = eft.verify_two_phi_matching_and_contact_range()
    r_core = eft.verify_core_quantum_stability()
    r_vac = audit_vacuum_causality_and_unitarity()
    r_uv = verify_heavy_scalar_uv_completion()
    r_stor = audit_design_conditions_and_storage()

    _plot_eft_matching(r_rel, r_2phi, r_core, args.output)
    _plot_sextic_and_causality(r_vac, r_uv, r_stor, args.output)
    _plot_validity_map(r_vac, r_stor, args.output)

    exp_dir = Path(__file__).resolve().parent
    scripts = ["model_a_eft_matching.py", "model_a_sextic_viability.py"]
    versions = {
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "scipy": importlib.metadata.version("scipy"),
        "matplotlib": importlib.metadata.version("matplotlib"),
    }
    (args.output / "environment.txt").write_text(
        "\n".join(f"{k}=={v}" for k, v in versions.items()) + "\n", encoding="utf-8"
    )

    result = {
        "date_local": "2026-12-03",
        "scripts_sha256": {
            s: hashlib.sha256((exp_dir / s).read_bytes()).hexdigest() for s in scripts
        },
        "versions": versions,
        "study1_relativistic_matching": {k: v for k, v in r_rel.items() if k != "curves"},
        "study1_two_phi_matching": {k: v for k, v in r_2phi.items() if k != "curves"},
        "study1_core_quantum": {k: v for k, v in r_core.items() if k != "curves"},
        "study2_vacuum_causality": {k: v for k, v in r_vac.items() if k != "curves"},
        "study2_heavy_scalar_uv": {k: v for k, v in r_uv.items() if k != "curves"},
        "design_conditions_storage": {k: v for k, v in r_stor.items() if k != "curves"},
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
