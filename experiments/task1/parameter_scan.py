"""R1.1: Model A parameter-space exploration, grid convergence, EFT/contact checks,
relativistic-NR comparison, SI scaling, and representative parameter sets.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import model_a_physics as mp


def evaluate_point_constraints(params: mp.ModelAParams, droplet_radius_m: float = 0.05) -> dict[str, Any]:
    """Evaluate all vacuum, unitarity, EFT, naturalness, contact, and EM diagnostic checks."""
    xi = params.xi
    lam4 = params.lam4_phys
    lam6 = params.lam6
    m_ev = params.mass_ev
    lam_ev = params.lambda_cutoff_ev
    kappa = params.kappa
    ratio_lm = lam_ev / m_ev

    # 1. Vacuum stability (necessary & sufficient: xi >= 3/16)
    vac_stable = xi >= (3.0 / 16.0)
    vac_phase = (
        "false_vacuum"
        if xi < 3.0 / 16.0
        else ("global_stable_local_min" if xi < 0.25 else ("relativistic_qball" if xi < 10.0 else "nr_contact"))
    )

    # 2. Perturbative unitarity
    unitarity_lam4_4pi = lam4 < 4.0 * math.pi
    unitarity_lam4_8pi = lam4 < 8.0 * math.pi
    unitarity_lam6_4pi = lam6 < 4.0 * math.pi

    # 3. EFT expansion validity at saturation & high density
    rho_sat_over_lam2 = params.rho_sat_over_lambda2
    eft_sat_valid = rho_sat_over_lam2 <= 0.1
    eft_10x_sat_ratio = 10.0 * rho_sat_over_lam2
    eft_100x_sat_ratio = 100.0 * rho_sat_over_lam2
    max_mult_eft_0p1 = 0.1 / max(rho_sat_over_lam2, 1e-300)
    max_mult_eft_1p0 = 1.0 / max(rho_sat_over_lam2, 1e-300)

    # 4. 1-loop radiative naturalness
    if ratio_lm > 1.0:
        delta_lam4_log = (3.0 * lam6 / (8.0 * (math.pi ** 2))) * math.log(ratio_lm ** 2) / (ratio_lm ** 2)
    else:
        delta_lam4_log = float("inf")
    natural_lam4 = lam4 >= delta_lam4_log

    # Portal radiative checks: 1-loop phi contribution to c_6 and lam4
    c6 = params.c6_ev_m2
    delta_c6_phi = (abs(kappa) ** 3) / (64.0 * (math.pi ** 2) * (mp.MASS_PHI_EV ** 2))
    delta_c6_over_c6 = delta_c6_phi / max(c6, 1e-300)
    portal_c6_natural = delta_c6_over_c6 < 0.1

    log_lam_mphi = max(0.0, math.log((lam_ev ** 2) / (mp.MASS_PHI_EV ** 2)))
    delta_lam4_phi = (kappa ** 2) / (32.0 * (math.pi ** 2)) * log_lam_mphi
    portal_lam4_natural = delta_lam4_phi <= lam4

    # 5. Three-scale contact approximation checks (when vac_stable)
    if vac_stable:
        sat = mp.saturation_properties(params)
        delta_surf_m = sat["delta_surf_10_90_m"]
        e_bind_ev = sat["e_bind_ev"]
        q_surf_ev = mp.HBARC_EV_M / max(delta_surf_m, 1e-300)
        q_bind_ev = math.sqrt(max(0.0, 2.0 * m_ev * e_bind_ev))
        q_char_ev = max(q_surf_ev, q_bind_ev)

        portal_loop_ratio = (kappa ** 2) / (32.0 * (math.pi ** 2) * max(lam4, 1e-300))
        b_R = float(abs(mp.two_phi_form_factor_b_diff(mp.LAMBDA_PHI_M / droplet_radius_m)))
        b_surf = float(abs(mp.two_phi_form_factor_b_diff(mp.LAMBDA_PHI_M / max(delta_surf_m, 1e-300))))
        b_q = float(abs(mp.two_phi_form_factor_b_diff(q_char_ev / mp.MASS_PHI_EV)))

        contact_err_R = portal_loop_ratio * b_R
        contact_err_surf = portal_loop_ratio * b_surf
        contact_err_q = portal_loop_ratio * b_q
        # Contact holds if nonlocal 2-phi correction is < 5% across all 3 scales
        contact_valid_all3 = (contact_err_R < 0.05) and (contact_err_surf < 0.05) and (contact_err_q < 0.05)
        two_phi_threshold_below = q_char_ev < 2.0 * mp.MASS_PHI_EV
        em_transparent_10t = sat["EM_transparent_90pct_10T"]
        delta_m2_phi = sat["delta_m2_phi_exact_ev2"]
    else:
        sat = {}
        delta_surf_m = float("nan")
        q_char_ev = float("nan")
        portal_loop_ratio = float("nan")
        contact_err_R = float("nan")
        contact_err_surf = float("nan")
        contact_err_q = float("nan")
        contact_valid_all3 = False
        two_phi_threshold_below = False
        em_transparent_10t = False
        delta_m2_phi = float("nan")

    core_valid = (
        vac_stable
        and (ratio_lm > 1.0)
        and unitarity_lam4_4pi
        and unitarity_lam6_4pi
        and eft_sat_valid
        and natural_lam4
        and portal_c6_natural
        and portal_lam4_natural
        and contact_valid_all3
    )

    return {
        "vacuum_stable": vac_stable,
        "vacuum_phase": vac_phase,
        "unitarity_lam4_4pi": unitarity_lam4_4pi,
        "unitarity_lam4_8pi": unitarity_lam4_8pi,
        "eft_sat_valid": eft_sat_valid,
        "rho_sat_over_lam2": float(rho_sat_over_lam2),
        "eft_10x_sat_ratio": float(eft_10x_sat_ratio),
        "eft_100x_sat_ratio": float(eft_100x_sat_ratio),
        "max_density_mult_eft_0p1": float(max_mult_eft_0p1),
        "max_density_mult_eft_1p0": float(max_mult_eft_1p0),
        "delta_lam4_log": float(delta_lam4_log),
        "natural_lam4": natural_lam4,
        "delta_c6_over_c6_phi": float(delta_c6_over_c6),
        "portal_c6_natural": portal_c6_natural,
        "delta_lam4_phi": float(delta_lam4_phi),
        "portal_lam4_natural": portal_lam4_natural,
        "delta_surf_m": float(delta_surf_m),
        "delta_surf_over_lam2phi": float(delta_surf_m / mp.LAMBDA_2PHI_M) if vac_stable else float("nan"),
        "q_char_ev": float(q_char_ev),
        "q_char_over_2mphi": float(q_char_ev / (2.0 * mp.MASS_PHI_EV)) if vac_stable else float("nan"),
        "q_char_over_Lambda": float(q_char_ev / lam_ev) if vac_stable else float("nan"),
        "portal_loop_ratio": float(portal_loop_ratio),
        "contact_err_R": float(contact_err_R),
        "contact_err_surf": float(contact_err_surf),
        "contact_err_q": float(contact_err_q),
        "contact_valid_all3": contact_valid_all3,
        "two_phi_threshold_below": two_phi_threshold_below,
        "delta_m2_phi_ev2": float(delta_m2_phi),
        "EM_transparent_90pct_10T": em_transparent_10t,
        "core_valid": core_valid,
    }


def _classify_2d_lam4_ratio_grid(n_pts: int, lam6: float = 1.0) -> dict[str, Any]:
    """Classify (lam4, Lambda/M) log-grid at fixed lam6 (M-independent slice for kappa=0)."""
    lam4_grid = np.geomspace(1e-6, 15.0, n_pts)
    lr_grid = np.geomspace(1.5, 1e4, n_pts)
    l4_m, lr_m = np.meshgrid(lam4_grid, lr_grid, indexing="ij")

    xi_m = lam6 / ((l4_m ** 2) * (lr_m ** 2))
    rho_ratio = 0.75 * l4_m / lam6
    delta_l4_log = (3.0 * lam6 / (8.0 * (math.pi ** 2))) * np.log(lr_m ** 2) / (lr_m ** 2)

    # Status codes matching baseline model_a_sextic_viability.py:
    # 5: Valid NR EFT (xi >= 10), 4: Valid relativistic Q-ball EFT (3/16 <= xi < 10)
    # 3: Radiative fine-tuning, 2: EFT breakdown, 1: False vacuum, 0: Non-perturbative
    status = np.full(l4_m.shape, 5, dtype=int)
    status[xi_m < 10.0] = 4
    status[delta_l4_log > l4_m] = 3
    status[rho_ratio > 0.1] = 2
    status[xi_m < (3.0 / 16.0)] = 1
    status[l4_m > 4.0 * math.pi] = 0

    total = float(status.size)
    counts = {
        "valid_NR_EFT": int(np.sum(status == 5)),
        "valid_Qball_EFT": int(np.sum(status == 4)),
        "valid_total": int(np.sum((status == 5) | (status == 4))),
        "radiative_finetuned": int(np.sum(status == 3)),
        "eft_breakdown": int(np.sum(status == 2)),
        "false_vacuum": int(np.sum(status == 1)),
        "non_perturbative": int(np.sum(status == 0)),
    }
    fractions = {k: v / total for k, v in counts.items()}
    return {
        "n_pts_per_axis": n_pts,
        "lam6": lam6,
        "lam4_grid": lam4_grid,
        "lr_grid": lr_grid,
        "status": status,
        "counts": counts,
        "fractions": fractions,
    }


def _classify_2d_mass_kappa_grid(n_pts: int, lam4: float = 1e-2, lam_over_m: float = 10.0, lam6: float = 1.0) -> dict[str, Any]:
    """Classify (M, kappa) log-grid at fixed (lam4, Lambda/M, lam6) including contact, naturalness & EM window."""
    m_grid = np.geomspace(1e-6, 1e9, n_pts)
    k_grid = np.geomspace(1e-20, 1.0, n_pts)
    m_m, k_m = np.meshgrid(m_grid, k_grid, indexing="ij")

    lam_m = lam_over_m * m_m
    c6_m = lam6 / (lam_m ** 2)
    rho_sat_m = 0.75 * lam4 / c6_m

    # 1. Portal c6 naturalness: kappa^3 / (64 pi^2 m_phi^2) < 0.1 * c6
    delta_c6_m = (k_m ** 3) / (64.0 * (math.pi ** 2) * (mp.MASS_PHI_EV ** 2))
    ok_c6 = delta_c6_m < 0.1 * c6_m

    # 2. Portal lam4 naturalness: kappa^2/(32 pi^2) * max(0, ln(Lambda^2/m_phi^2)) <= lam4
    log_fac = np.maximum(0.0, np.log((lam_m ** 2) / (mp.MASS_PHI_EV ** 2)))
    delta_l4_phi = (k_m ** 2) / (32.0 * (math.pi ** 2)) * log_fac
    ok_l4_phi = delta_l4_phi <= lam4

    # 3. 3-scale contact check: surface thickness ell_0 = 4*sqrt(c6)/(sqrt(3)*lam4)
    ell0_ev_inv = 4.0 * np.sqrt(c6_m) / (math.sqrt(3.0) * lam4)
    delta_surf_ev_inv = ell0_ev_inv * math.log(9.0)
    q_surf_ev = 1.0 / delta_surf_ev_inv
    xi_val = lam6 / ((lam4 ** 2) * (lam_over_m ** 2))
    e_bind_ev = m_m * (1.0 - math.sqrt(1.0 - 3.0 / (16.0 * xi_val)))
    q_char_ev = np.maximum(q_surf_ev, np.sqrt(2.0 * m_m * e_bind_ev))
    b_q = np.abs(mp.two_phi_form_factor_b_diff(q_char_ev / mp.MASS_PHI_EV))
    contact_err_q = ((k_m ** 2) / (32.0 * (math.pi ** 2) * lam4)) * b_q
    ok_contact = contact_err_q < 0.05

    # Diagnostic EM transparency (optional per R3, not exclusion!)
    delta_m2 = k_m * rho_sat_m
    em_90 = delta_m2 < mp.DELTA_M2_90_EXACT_EV2

    # Codes:
    # 0: Excluded by portal naturalness / contact breakdown
    # 1: Core valid + EM-suppressed dense mana (Delta m_phi^2 >= cutoff)
    # 2: Core valid + EM-transparent (Delta m_phi^2 < cutoff)
    valid = ok_c6 & ok_l4_phi & ok_contact
    status = np.zeros(m_m.shape, dtype=int)
    status[valid & (~em_90)] = 1
    status[valid & em_90] = 2

    total = float(status.size)
    return {
        "n_pts_per_axis": n_pts,
        "m_grid": m_grid,
        "k_grid": k_grid,
        "status": status,
        "valid_fraction": float(np.sum(valid) / total),
        "em_transparent_fraction": float(np.sum(status == 2) / total),
        "em_suppressed_fraction": float(np.sum(status == 1) / total),
    }


def _classify_2d_mass_ratio_grid(n_pts: int = 200, lam4: float = 1e-2, lam6: float = 1.0) -> dict[str, Any]:
    """Classify (M, Lambda/M) slice at fixed lam4=1e-2, lam6=1.0 showing SI u_bind & R_GR contours."""
    m_grid = np.geomspace(1e-6, 1e9, n_pts)
    lr_grid = np.geomspace(1.5, 1e4, n_pts)
    m_m, lr_m = np.meshgrid(m_grid, lr_grid, indexing="ij")

    xi_m = lam6 / ((lam4 ** 2) * (lr_m ** 2))
    delta_l4_log = (3.0 * lam6 / (8.0 * (math.pi ** 2))) * np.log(lr_m ** 2) / (lr_m ** 2)
    valid_vac = xi_m >= (3.0 / 16.0)
    valid_nat = lam4 >= delta_l4_log
    valid = valid_vac & valid_nat

    lam_m = lr_m * m_m
    c6_m = lam6 / (lam_m ** 2)
    rho_sat = 0.75 * lam4 / c6_m
    mu_sat = m_m * np.sqrt(np.maximum(1e-30, 1.0 - 3.0 / (16.0 * np.maximum(xi_m, 0.1876))))
    n_sat_ev3 = 2.0 * mu_sat * rho_sat
    e_bind_ev = m_m - mu_sat
    u_bind_j_m3 = (n_sat_ev3 / (mp.HBARC_EV_M ** 3)) * e_bind_ev * mp.EV_TO_J
    u_bind_j_m3 = np.where(valid, u_bind_j_m3, np.nan)

    rho_eff_kg_m3 = ((mu_sat * rho_sat + (m_m ** 2) * rho_sat - 0.5 * lam4 * rho_sat ** 2 + c6_m / 3.0 * rho_sat ** 3) * mp.DENSITY_EV4_TO_SI) / (mp.LIGHT_SPEED ** 2)
    # Use exact u_sat = (2*mu^2 - 0) wait: u_sat = mu_sat^2*rho + V_rel = 2*mu_sat^2*rho_sat at P=0!
    u_sat_ev4 = 2.0 * (mu_sat ** 2) * rho_sat
    rho_eff_kg_m3 = (u_sat_ev4 * mp.DENSITY_EV4_TO_SI) / (mp.LIGHT_SPEED ** 2)
    r_gr_0p2_m = np.sqrt(0.3 * (mp.LIGHT_SPEED ** 2) / (4.0 * math.pi * mp.G_NEWTON * rho_eff_kg_m3))

    return {
        "m_grid": m_grid,
        "lr_grid": lr_grid,
        "valid": valid,
        "valid_vac": valid_vac,
        "valid_nat": valid_nat,
        "xi": xi_m,
        "u_bind_j_m3": u_bind_j_m3,
        "r_gr_0p2_m": r_gr_0p2_m,
    }


def relativistic_vs_nr_sweep() -> dict[str, Any]:
    """Quantify relativistic vs NR differences across xi in [0.2, 1e4] and rho/rho_sat in [0.1, 100]."""
    mass = 1.0
    lam4 = 0.05
    xi_vals = np.geomspace(0.2, 1e4, 80)
    xi_rows = []
    for xi in (0.20, 0.25, 0.50, 1.0, 3.0, 10.0, 100.0, 1e4):
        c6 = xi * (lam4 ** 2) / (mass ** 2)
        p = mp.ModelAParams(mass_ev=mass, lam4_phys=lam4, lambda_cutoff_ev=math.sqrt(1.0 / c6))
        sat = mp.saturation_properties(p)
        b_ratio = p.b_eff_ev_m5 / p.b_naive_ev_m5
        n_ratio = sat["n_sat_ev3"] / sat["n_sat_nr_ev3"]
        e_ratio = sat["e_bind_ev"] / sat["e_bind_nr_ev"]
        xi_rows.append({
            "xi": float(xi),
            "b_eff_over_b_naive": float(b_ratio),
            "n_sat_rel_over_nr": float(n_ratio),
            "e_bind_rel_over_nr": float(e_ratio),
            "cs2_sat_rel": float(sat["cs2_sat"]),
            "cs2_sat_nr": float(3.0 / (16.0 * xi) * (1.0 - 0.75 / xi) / 1.0) if False else float(
                mp.nr_eos_from_n(sat["n_sat_nr_ev3"], mass, p.a_tree_ev_m2, p.b_naive_ev_m5)["cs2_nr"]
            ),
            "e_bind_rel_diff_pct": float(abs(sat["e_bind_ev"] - sat["e_bind_nr_ev"]) / sat["e_bind_ev"] * 100.0),
            "n_sat_rel_diff_pct": float(abs(sat["n_sat_ev3"] - sat["n_sat_nr_ev3"]) / sat["n_sat_ev3"] * 100.0),
        })

    # Density sweep rho / rho_sat in [0.1, 100] at xi = 1.0 (relativistic) and xi = 100.0 (NR)
    rho_mults = np.geomspace(0.1, 100.0, 100)
    density_sweeps = {}
    for xi_tag, xi_val in (("xi_1", 1.0), ("xi_100", 100.0)):
        c6 = xi_val * (lam4 ** 2) / (mass ** 2)
        rho_sat = 0.75 * lam4 / c6
        rho_arr = rho_mults * rho_sat
        rel_eos = mp.exact_relativistic_eos(rho_arr, mass, lam4, c6)
        a_tree = lam4 / (8.0 * (mass ** 2))
        b_eff = c6 / (24.0 * (mass ** 3)) - (lam4 ** 2) / (32.0 * (mass ** 5))
        # Compare NR evaluated at the same particle density n_exact
        nr_eos = mp.nr_eos_from_n(rel_eos["n_exact"], mass, a_tree, b_eff)
        density_sweeps[xi_tag] = {
            "rho_over_rho_sat": rho_mults.tolist(),
            "n_exact": rel_eos["n_exact"].tolist(),
            "mu_rel": rel_eos["mu_rel"].tolist(),
            "mu_nr": nr_eos["mu_tot"].tolist(),
            "u_excess_rel": rel_eos["u_nr_excess"].tolist(),
            "u_excess_nr": nr_eos["u_int"].tolist(),
            "P_rel": rel_eos["pressure"].tolist(),
            "P_nr": nr_eos["pressure"].tolist(),
            "cs2_rel": rel_eos["cs2"].tolist(),
            "cs2_nr": nr_eos["cs2_nr"].tolist(),
        }

    return {
        "xi_curve": {
            "xi": xi_vals.tolist(),
            "b_eff_over_b_naive": (1.0 - 0.75 / xi_vals).tolist(),
            "n_sat_rel_over_nr": np.sqrt(1.0 - 3.0 / (16.0 * xi_vals)).tolist(),
            "e_bind_over_M_rel": (1.0 - np.sqrt(1.0 - 3.0 / (16.0 * xi_vals))).tolist(),
            "e_bind_over_M_nr": (3.0 / (32.0 * xi_vals)).tolist(),
        },
        "xi_samples": xi_rows,
        "density_sweeps": density_sweeps,
    }


def build_representative_sets() -> list[dict[str, Any]]:
    """Construct 4 distinct, physically validated representative parameter sets."""
    candidates = [
        mp.ModelAParams(
            name="Set_A_Dilute_EM_Transparent",
            mass_ev=1.0,
            lam4_phys=1.0e-2,
            lambda_cutoff_ev=10.0,
            lam6=1.0,
            kappa=1.0e-8,
        ),
        mp.ModelAParams(
            name="Set_B_SubMeV_MacroSurface_EM_Transparent",
            mass_ev=1.0e-4,
            lam4_phys=1.0e-2,
            lambda_cutoff_ev=1.0e-3,
            lam6=1.0,
            kappa=1.0e-3,
        ),
        mp.ModelAParams(
            name="Set_C_Compact_HighEnergyDensity_EM_Suppressed",
            mass_ev=1.0e3,
            lam4_phys=1.0e-2,
            lambda_cutoff_ev=1.0e4,
            lam6=1.0,
            kappa=1.0e-6,
        ),
        mp.ModelAParams(
            name="Set_D_Relativistic_QBall_EFT",
            mass_ev=1.0,
            lam4_phys=0.1,
            lambda_cutoff_ev=math.sqrt(200.0),  # xi = 0.50 exactly
            lam6=1.0,
            kappa=1.0e-8,
        ),
    ]

    radii_m = [0.01, 1.0, 100.0, 1000.0]
    results = []
    for p in candidates:
        sat = mp.saturation_properties(p)
        checks = evaluate_point_constraints(p, droplet_radius_m=0.05)
        assert checks["core_valid"], f"Representative set {p.name} failed core EFT checks: {checks}"
        droplet_table = []
        for r_m in radii_m:
            vol = (4.0 / 3.0) * math.pi * (r_m ** 3)
            mass_kg = vol * sat["rho_mass_eff_kg_m3"]
            e_bind_j = vol * sat["u_bind_j_m3"]
            e_surf_j = 4.0 * math.pi * (r_m ** 2) * sat["sigma_surf_J_m2"]
            compactness = 2.0 * mp.G_NEWTON * mass_kg / (r_m * (mp.LIGHT_SPEED ** 2))
            b_r = float(abs(mp.two_phi_form_factor_b_diff(mp.LAMBDA_PHI_M / r_m)))
            contact_r = checks["portal_loop_ratio"] * b_r
            droplet_table.append({
                "R_m": r_m,
                "volume_m3": vol,
                "mass_kg": mass_kg,
                "E_bind_J": e_bind_j,
                "E_surf_J": e_surf_j,
                "GR_compactness": compactness,
                "contact_err_at_R": contact_r,
                "above_GR_0p2": compactness > 0.2,
                "above_R_min_approx": r_m > 3.0 * sat["delta_surf_10_90_m"],
            })

        # Energy-budget radii needed for 1 J, 1 kJ, 1 MJ, 1 GJ of binding energy
        budget_radii = {}
        for label, e_target in (("1J", 1.0), ("1kJ", 1e3), ("1MJ", 1e6), ("1GJ", 1e9)):
            r_req = (3.0 * e_target / (4.0 * math.pi * sat["u_bind_j_m3"])) ** (1.0 / 3.0)
            budget_radii[label] = r_req

        results.append({
            "name": p.name,
            "params": {
                "M_eV": p.mass_ev,
                "lam4_phys": p.lam4_phys,
                "Lambda_eV": p.lambda_cutoff_ev,
                "lam6": p.lam6,
                "kappa": p.kappa,
            },
            "saturation": sat,
            "constraints": checks,
            "cm_to_km_droplets": droplet_table,
            "binding_energy_budget_radii_m": budget_radii,
        })
    return results


def analyze_impossibility_walls_and_lam6_scaling() -> dict[str, Any]:
    """Quantify exact parameter trade-offs, impossibility walls, and lam6 scaling."""
    # 1. Exact maximum achievable u_bind(M) inside core EFT-valid domain (lam6=1, xi >= 10)
    # u_bind ~ (9 M^4 / (64 lam4 xi^2)), maximized at smallest valid lam4 (naturalness floor) and xi=10.
    # Naturalness floor: lam4 = (3 lam6 / (8 pi^2)) * (lam4^2 xi / lam6) * ln(Lambda^2/M^2)
    # => lam4 * xi * ln(lam6 / (lam4^2 xi)) = 8 pi^2 / 3.
    # Also EFT cutoff requires lam4 <= 2/15.
    m_vals = np.geomspace(1e-6, 1e9, 40)
    max_ubind_nr = []
    max_ubind_rel = []
    min_delta_surf = []
    for m_ev in m_vals:
        best_nr = 0.0
        best_rel = 0.0
        best_ds = float("inf")
        for xi_v in (0.25, 0.5, 1.0, 3.0, 10.0, 50.0, 100.0):
            for l4 in np.geomspace(1e-6, 2.0 / 15.0, 80):
                lr = 1.0 / (l4 * math.sqrt(xi_v))
                if lr <= 1.2:
                    continue
                d_l4 = (3.0 / (8.0 * math.pi ** 2)) * math.log(lr ** 2) / (lr ** 2)
                if l4 < d_l4:
                    continue
                p = mp.ModelAParams(mass_ev=float(m_ev), lam4_phys=float(l4), lambda_cutoff_ev=float(lr * m_ev), lam6=1.0)
                sat = mp.saturation_properties(p)
                best_rel = max(best_rel, sat["u_bind_j_m3"])
                if xi_v >= 10.0:
                    best_nr = max(best_nr, sat["u_bind_j_m3"])
                best_ds = min(best_ds, sat["delta_surf_10_90_m"])
        max_ubind_nr.append(float(best_nr))
        max_ubind_rel.append(float(best_rel))
        min_delta_surf.append(float(best_ds))

    # 2. Explicit lam6 scaling verification at fixed Lambda_eff = Lambda / sqrt(lam6)
    lam6_rows = []
    for lam6_val in (0.1, 1.0, 4.0 * math.pi):
        lam_ev = 10.0 * math.sqrt(lam6_val)  # keeps Lambda_eff = 10 eV fixed
        p = mp.ModelAParams(mass_ev=1.0, lam4_phys=1e-2, lambda_cutoff_ev=lam_ev, lam6=lam6_val, kappa=1e-8)
        sat = mp.saturation_properties(p)
        chk = evaluate_point_constraints(p)
        lam6_rows.append({
            "lam6": float(lam6_val),
            "Lambda_eV": float(lam_ev),
            "Lambda_eff_eV": float(p.lambda_eff_ev),
            "xi": sat["xi"],
            "rho_sat_over_Lambda2": chk["rho_sat_over_lam2"],
            "u_bind_J_m3": sat["u_bind_j_m3"],
            "eft_sat_valid": chk["eft_sat_valid"],
        })

    return {
        "M_eV": m_vals.tolist(),
        "max_u_bind_J_m3_NR_EFT": max_ubind_nr,
        "max_u_bind_J_m3_Rel_EFT": max_ubind_rel,
        "min_delta_surf_m": min_delta_surf,
        "lam6_scaling_check": lam6_rows,
        "em_wall_note": (
            "Requiring both P_EM_10T >= 0.90 (kappa * rho_sat < 5.087e-8 eV^2) and strong portal kappa ~ 1e-2 "
            "forces rho_sat < 5e-6 eV^2, capping u_bind; conversely, high-u_bind (M >= 1 keV) regimes either "
            "suppress 10 T EM conversion inside dense mana (allowed by R3) or require tiny kappa."
        ),
    }


def run_parameter_scan() -> dict[str, Any]:
    """Run full R1.1 parameter space exploration and grid convergence verification."""
    # 1. 2D (lam4, Lambda/M) convergence check: 200x200 vs 400x400
    g200 = _classify_2d_lam4_ratio_grid(200, lam6=1.0)
    g400 = _classify_2d_lam4_ratio_grid(400, lam6=1.0)
    conv_shifts = {
        k: abs(g400["fractions"][k] - g200["fractions"][k])
        for k in g200["fractions"]
    }
    max_shift_lam4 = max(conv_shifts.values())
    assert max_shift_lam4 < 0.01, f"2x refinement shift exceeded 1%: {max_shift_lam4}"

    # 2. 2D (M, kappa) convergence check: 160x160 vs 320x320
    mk160 = _classify_2d_mass_kappa_grid(160)
    mk320 = _classify_2d_mass_kappa_grid(320)
    shift_mk_valid = abs(mk320["valid_fraction"] - mk160["valid_fraction"])
    shift_mk_em = abs(mk320["em_transparent_fraction"] - mk160["em_transparent_fraction"])
    assert max(shift_mk_valid, shift_mk_em) < 0.01, "2x refinement shift on (M, kappa) exceeded 1%"

    # 3. 2D (M, Lambda/M) slice for SI contours
    m_lr_map = _classify_2d_mass_ratio_grid(180)

    # 4. Relativistic vs NR sweep
    rel_nr = relativistic_vs_nr_sweep()

    # 5. Representative sets & impossibility walls
    rep_sets = build_representative_sets()
    walls = analyze_impossibility_walls_and_lam6_scaling()

    return {
        "grid_2d_lam4_ratio_coarse": g200,
        "grid_2d_lam4_ratio_fine": g400,
        "convergence_lam4_ratio_max_abs_shift": float(max_shift_lam4),
        "convergence_lam4_ratio_shifts": conv_shifts,
        "grid_2d_mass_kappa_coarse": mk160,
        "grid_2d_mass_kappa_fine": mk320,
        "convergence_mass_kappa_shifts": {
            "valid_fraction_shift": float(shift_mk_valid),
            "em_transparent_shift": float(shift_mk_em),
        },
        "grid_2d_mass_ratio": m_lr_map,
        "rel_vs_nr": rel_nr,
        "representative_sets": rep_sets,
        "walls_and_lam6": walls,
        "domain_classification": {
            "necessary_condition": "xi = lam6 * M^2 / (lam4^2 * Lambda^2) >= 3/16 and lam4 < 8*pi (vacuum lower bound & tree unitarity)",
            "sufficient_condition_within_1loop_EFT": (
                "xi >= 3/16 (or >= 10 for NR), lam4 <= min(2*lam6/15, 4*pi), "
                "lam4 >= (3*lam6/(8*pi^2))*(M/Lambda)^2*ln(Lambda^2/M^2), "
                "portal naturalness delta_c6/c6 < 0.1 and delta_lam4_phi <= lam4, and 3-scale contact error < 5%"
            ),
            "finite_numerical_scan_subset": (
                "lam4 in [1e-6, 15], Lambda/M in [1.5, 1e4], M in [1e-6, 1e9] eV, kappa in [1e-20, 1]"
            ),
        },
    }
