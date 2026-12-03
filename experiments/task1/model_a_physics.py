"""First-principles Model A Lagrangian equations, SI conversions, and baseline cross-checks.

Lagrangian (Heaviside-Lorentz natural units, hbar = c = 1, signature (+,-,-,-)):
    L = L_GR + L_{EM+phi} + |d_mu psi|^2 - M^2 |psi|^2
        + (lambda_4 / 2) |psi|^4 - (c_6 / 3) |psi|^6 - (kappa / 2) phi^2 |psi|^2
    with c_6 = lambda_6 / Lambda^2, and
    L_{EM+phi} = (1/2)(E^2 - B^2) + (1/2)(dot{phi}^2 - |grad phi|^2 - m_phi^2 phi^2) + g phi E.B.

All formulas are derived directly from L without altering the Lagrangian structure.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Idempotent repository path setup (needed when importing read-only baselines)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
for _p in (str(REPO_ROOT), str(EXPERIMENTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Physical constants (exact match with read-only baseline modules)
# ---------------------------------------------------------------------------
ALPHA = 7.2973525643e-3
ELECTRON_MASS_EV = 510998.95069
PROTON_RMS_FM = 0.84075
HBARC_EV_FM = 197326980.4
HBARC_EV_M = HBARC_EV_FM * 1e-15
LIGHT_SPEED = 299792458.0
HBAR_SI = 1.054571817e-34
EV_TO_J = 1.602176634e-19
EV_TO_KG = 1.78266192e-36
G_NEWTON = 6.67430e-11
MU_ZERO = 1.25663706127e-6
BOHR_MAGNETON = 5.7883817982e-5
KB_SI = 1.380649e-23
KB_EV_PER_K = KB_SI / EV_TO_J

CHARGE_HL = math.sqrt(4.0 * math.pi * ALPHA)
TESLA_EV_SQUARED = 2.0 * ELECTRON_MASS_EV * BOHR_MAGNETON / CHARGE_HL
DENSITY_EV4_TO_SI = EV_TO_J / (HBARC_EV_M ** 3)  # eV^4 -> J/m^3

# Representative magic-field baseline
MASS_PHI_EV = 1.0e-5
G_PHI_ME = 1.0e-5
G_PHI_EV_INV = G_PHI_ME / ELECTRON_MASS_EV
LAMBDA_PHI_M = HBARC_EV_M / MASS_PHI_EV
LAMBDA_2PHI_M = 0.5 * LAMBDA_PHI_M
LAMBDA_PHI_CM = LAMBDA_PHI_M * 100.0
LAMBDA_2PHI_CM = LAMBDA_2PHI_M * 100.0

# 10 T visible-light (2.0 eV) EM conversion diagnostic benchmark
BEAM_ENERGY_EV_REF = 2.0
B_FIELD_REF_T = 10.0
STRENGTH_10T_EV2 = G_PHI_EV_INV * TESLA_EV_SQUARED * B_FIELD_REF_T
M_EFF2_90PCT_EXACT_EV2 = (2.0 * BEAM_ENERGY_EV_REF * STRENGTH_10T_EV2) / 3.0
DELTA_M2_90_EXACT_EV2 = M_EFF2_90PCT_EXACT_EV2 - (MASS_PHI_EV ** 2)
M_EFF2_50PCT_EXACT_EV2 = 2.0 * BEAM_ENERGY_EV_REF * STRENGTH_10T_EV2
DELTA_M2_50_EXACT_EV2 = M_EFF2_50PCT_EXACT_EV2 - (MASS_PHI_EV ** 2)

# Hardy N=4 matter stability certificate benchmark from matter-stability-region.json
HARDY_G_ME_UPPER = 0.010139093584111407


@dataclass(frozen=True)
class ModelAParams:
    """Microscopic parameter tuple for Model A + magic-field portal."""

    mass_ev: float
    lam4_phys: float
    lambda_cutoff_ev: float
    lam6: float = 1.0
    kappa: float = 0.0
    name: str = ""

    @property
    def c6_ev_m2(self) -> float:
        return self.lam6 / (self.lambda_cutoff_ev ** 2)

    @property
    def lambda_eff_ev(self) -> float:
        """Effective cutoff Lambda_eff = Lambda / sqrt(lam6) entering c_6 = 1 / Lambda_eff^2."""
        return self.lambda_cutoff_ev / math.sqrt(self.lam6)

    @property
    def xi(self) -> float:
        """Dimensionless relativistic-NR control parameter xi = c_6 M^2 / lam4^2."""
        return self.c6_ev_m2 * (self.mass_ev ** 2) / (self.lam4_phys ** 2)

    @property
    def rho_sat_ev2(self) -> float:
        return 0.75 * self.lam4_phys / self.c6_ev_m2

    @property
    def rho_sat_over_lambda2(self) -> float:
        return 0.75 * self.lam4_phys / self.lam6

    @property
    def a_tree_ev_m2(self) -> float:
        return self.lam4_phys / (8.0 * (self.mass_ev ** 2))

    @property
    def b_naive_ev_m5(self) -> float:
        return self.c6_ev_m2 / (24.0 * (self.mass_ev ** 3))

    @property
    def b_eff_ev_m5(self) -> float:
        return self.b_naive_ev_m5 - (self.lam4_phys ** 2) / (32.0 * (self.mass_ev ** 5))


def exact_relativistic_eos(rho: Any, mass: float, lam4: float, c6: float) -> dict[str, np.ndarray]:
    """Exact relativistic uniform-condensate EOS derived from L.

    For psi(t) = sqrt(rho) * exp(-i * mu_rel * t) with phi = 0:
      V_rel(rho) = M^2 rho - (lam4/2) rho^2 + (c6/3) rho^3
      mu_rel^2   = V'_rel(rho) = M^2 - lam4 rho + c6 rho^2
      n          = 2 mu_rel rho                 (Noether charge density J^0)
      u_rel      = mu_rel^2 rho + V_rel(rho)    (T^00)
      P          = mu_rel^2 rho - V_rel(rho)    (isotropic pressure T^ii)
      c_s^2      = dP / du = rho V'' / (2 V' + rho V'')
      K_thermo   = n dP / dn = (u_rel + P) c_s^2
    """
    rho_arr = np.asarray(rho, dtype=float)
    v_rel = (mass ** 2) * rho_arr - 0.5 * lam4 * (rho_arr ** 2) + (c6 / 3.0) * (rho_arr ** 3)
    dv = (mass ** 2) - lam4 * rho_arr + c6 * (rho_arr ** 2)
    d2v = -lam4 + 2.0 * c6 * rho_arr

    valid_mu = dv >= 0.0
    mu_rel = np.where(valid_mu, np.sqrt(np.maximum(0.0, dv)), np.nan)
    n_exact = 2.0 * mu_rel * rho_arr
    u_rel = dv * rho_arr + v_rel
    # Exact cancellation-free pressure P = mu_rel^2*rho - V_rel = -(lam4/2)*rho^2 + (2*c6/3)*rho^3
    pressure = -0.5 * lam4 * (rho_arr ** 2) + (2.0 * c6 / 3.0) * (rho_arr ** 3)

    # Cancellation-safe excess energy u_rel - M*n for small rho
    delta_mu = np.where(
        valid_mu,
        (-lam4 * rho_arr + c6 * (rho_arr ** 2)) / np.maximum(mu_rel + mass, 1e-300),
        np.nan,
    )
    u_nr_excess = rho_arr * (delta_mu ** 2) - 0.5 * lam4 * (rho_arr ** 2) + (c6 / 3.0) * (rho_arr ** 3)

    denom = 2.0 * dv + rho_arr * d2v
    mask_cs2 = valid_mu & (denom > 0.0)
    safe_denom = np.where(mask_cs2, denom, 1.0)
    cs2 = np.where(mask_cs2, (rho_arr * d2v) / safe_denom, np.nan)
    bulk_mod = np.where(valid_mu & np.isfinite(cs2), (u_rel + pressure) * cs2, np.nan)
    bulk_mod_u = np.where(valid_mu & np.isfinite(cs2), u_rel * cs2, np.nan)

    return {
        "rho": rho_arr,
        "V_rel": v_rel,
        "dV_drho": dv,
        "d2V_drho2": d2v,
        "mu_rel": mu_rel,
        "n_exact": n_exact,
        "u_rel": u_rel,
        "u_nr_excess": u_nr_excess,
        "pressure": pressure,
        "cs2": cs2,
        "K_thermo": bulk_mod,
        "u_dP_du": bulk_mod_u,
    }


def nr_eos_from_n(n_vals: Any, mass: float, a_coeff: float, b_coeff: float) -> dict[str, np.ndarray]:
    """Non-relativistic GP EFT EOS u_NR = -a n^2 + b n^3 (excluding rest mass M n)."""
    n_arr = np.asarray(n_vals, dtype=float)
    u_int = -a_coeff * (n_arr ** 2) + b_coeff * (n_arr ** 3)
    u_tot = mass * n_arr + u_int
    mu_nr = -2.0 * a_coeff * n_arr + 3.0 * b_coeff * (n_arr ** 2)
    pressure = -a_coeff * (n_arr ** 2) + 2.0 * b_coeff * (n_arr ** 3)
    k_nr = -2.0 * a_coeff * (n_arr ** 2) + 6.0 * b_coeff * (n_arr ** 3)
    cs2_nr = k_nr / np.maximum(mass * n_arr, 1e-300)
    return {
        "n": n_arr,
        "u_int": u_int,
        "u_tot": u_tot,
        "mu_shift": mu_nr,
        "mu_tot": mass + mu_nr,
        "pressure": pressure,
        "K_nr": k_nr,
        "cs2_nr": cs2_nr,
    }


def saturation_properties(params: ModelAParams) -> dict[str, float]:
    """Compute exact relativistic and NR saturation properties + SI conversions."""
    xi = params.xi
    m_ev = params.mass_ev
    lam4 = params.lam4_phys
    c6 = params.c6_ev_m2
    if xi < 3.0 / 16.0:
        raise ValueError(f"Unstable false vacuum xi={xi:.6g} < 3/16; saturation state is not globally stable.")

    rho_sat = 0.75 * lam4 / c6
    eos_sat = exact_relativistic_eos(rho_sat, m_ev, lam4, c6)
    mu_sat = float(eos_sat["mu_rel"])
    n_sat_ev3 = float(eos_sat["n_exact"])
    u_sat_ev4 = float(eos_sat["u_rel"])
    cs2_sat = float(eos_sat["cs2"])
    k_sat_ev4 = float(eos_sat["K_thermo"])

    e_bind_ev = m_ev - mu_sat
    e_bind_over_m = 1.0 - math.sqrt(1.0 - 3.0 / (16.0 * xi))
    n_sat_nr_ev3 = 1.5 * lam4 * m_ev / c6
    e_bind_nr_ev = m_ev * (3.0 / (32.0 * xi))

    # Spinodal density: dP/drho = 0 => rho_spin = lam4/(2*c6) = (2/3)*rho_sat
    rho_spin = 0.5 * lam4 / c6
    if xi >= 0.25:
        eos_spin = exact_relativistic_eos(rho_spin, m_ev, lam4, c6)
        n_spin_ev3 = float(eos_spin["n_exact"])
    else:
        n_spin_ev3 = float("nan")  # rho_spin lies inside the mu_rel^2 < 0 spinodal gap (rho_-, rho_+)

    # SI conversions
    n_sat_m3 = n_sat_ev3 / (HBARC_EV_M ** 3)
    rho_rest_kg_m3 = n_sat_m3 * m_ev * EV_TO_KG
    rho_eff_kg_m3 = (u_sat_ev4 * DENSITY_EV4_TO_SI) / (LIGHT_SPEED ** 2)
    u_sat_j_m3 = u_sat_ev4 * DENSITY_EV4_TO_SI
    u_bind_j_m3 = n_sat_m3 * e_bind_ev * EV_TO_J
    k_sat_pa = k_sat_ev4 * DENSITY_EV4_TO_SI
    cs_m_s = math.sqrt(cs2_sat) * LIGHT_SPEED

    # Exact 1D planar interface healing / surface scales (verified numerically in droplet_and_eos.py)
    # 1D kink: rho(x) = rho_sat / (1 + exp(2*x / ell_0)), ell_0 = 4 * sqrt(c6) / (sqrt(3) * lam4)
    ell_0_ev_inv = 4.0 * math.sqrt(c6) / (math.sqrt(3.0) * lam4)
    ell_0_m = ell_0_ev_inv * HBARC_EV_M
    delta_surf_10_90_m = ell_0_m * math.log(9.0)  # exact 10%-90% width
    sigma_surf_ev3 = (3.0 * math.sqrt(3.0) / 32.0) * (lam4 ** 2) / (c6 ** 1.5)
    sigma_surf_j_m2 = sigma_surf_ev3 * EV_TO_J / (HBARC_EV_M ** 2)

    # In-medium phi mass shift at saturation: exact kappa * rho_sat vs NR kappa * n_sat/(2M)
    delta_m2_exact_ev2 = params.kappa * rho_sat
    delta_m2_nr_ev2 = params.kappa * n_sat_ev3 / (2.0 * m_ev)
    m_phi_eff_ev = (
        math.sqrt(MASS_PHI_EV ** 2 + delta_m2_exact_ev2)
        if (MASS_PHI_EV ** 2 + delta_m2_exact_ev2) >= 0.0
        else float("nan")
    )
    if MASS_PHI_EV ** 2 + delta_m2_exact_ev2 > 0.0:
        mismatch_10t = (MASS_PHI_EV ** 2 + delta_m2_exact_ev2) / (2.0 * BEAM_ENERGY_EV_REF)
        pmax_10t = (STRENGTH_10T_EV2 ** 2) / (STRENGTH_10T_EV2 ** 2 + mismatch_10t ** 2)
    else:
        pmax_10t = 0.0

    # Specific binding energy (J/kg of total rest mass M*N, and J/kg of bound droplet mass mu_sat*N)
    e_bind_j_per_kg_rest = e_bind_over_m * (LIGHT_SPEED ** 2)
    e_bind_j_per_kg_bound = (e_bind_ev / mu_sat) * (LIGHT_SPEED ** 2) if mu_sat > 0.0 else float("inf")

    # Gravitational crossover scales: |E_grav| = (16*pi^2/15)*G*rho^2*R^5 vs (4*pi/3)*R^3*rho*c^2*(|e_bind|/M)
    r_grav_bulk_m = math.sqrt((5.0 * e_bind_ev / m_ev * (LIGHT_SPEED ** 2)) / (4.0 * math.pi * G_NEWTON * rho_rest_kg_m3))
    m_grav_bulk_kg = (4.0 / 3.0) * math.pi * (r_grav_bulk_m ** 3) * rho_rest_kg_m3
    r_grav_compress_m = math.sqrt((3.0 * k_sat_pa) / (2.0 * math.pi * G_NEWTON * (rho_eff_kg_m3 ** 2)))
    r_gr_0p2_m = math.sqrt(0.3 * (LIGHT_SPEED ** 2) / (4.0 * math.pi * G_NEWTON * rho_eff_kg_m3))
    m_gr_0p2_kg = (4.0 / 3.0) * math.pi * (r_gr_0p2_m ** 3) * rho_eff_kg_m3

    # Finite-T and many-body static bounds
    t_evap_k = e_bind_ev / KB_EV_PER_K
    zeta_3_2 = 2.612375348685488
    k_b_t_c_ev = (2.0 * math.pi * (HBARC_EV_M ** 2) / m_ev) * ((n_sat_m3 / zeta_3_2) ** (2.0 / 3.0))
    t_bec_k = k_b_t_c_ev / KB_EV_PER_K
    a_core_ev_inv = lam4 / (32.0 * math.pi * m_ev)
    na3_core = n_sat_ev3 * (a_core_ev_inv ** 3)
    delta_lhy_core = (128.0 / (15.0 * math.sqrt(math.pi))) * math.sqrt(na3_core)
    quantum_depletion_frac = (8.0 / (3.0 * math.sqrt(math.pi))) * math.sqrt(na3_core)

    return {
        "xi": float(xi),
        "rho_sat_ev2": float(rho_sat),
        "rho_sat_over_lambda2": float(params.rho_sat_over_lambda2),
        "mu_sat_ev": float(mu_sat),
        "n_sat_ev3": float(n_sat_ev3),
        "n_sat_nr_ev3": float(n_sat_nr_ev3),
        "n_spinodal_ev3": float(n_spin_ev3),
        "n_sat_m3": float(n_sat_m3),
        "rho_mass_rest_kg_m3": float(rho_rest_kg_m3),
        "rho_mass_eff_kg_m3": float(rho_eff_kg_m3),
        "u_sat_j_m3": float(u_sat_j_m3),
        "u_bind_j_m3": float(u_bind_j_m3),
        "e_bind_ev": float(e_bind_ev),
        "e_bind_over_M": float(e_bind_over_m),
        "e_bind_nr_ev": float(e_bind_nr_ev),
        "e_bind_J_per_kg_rest": float(e_bind_j_per_kg_rest),
        "e_bind_J_per_kg_bound": float(e_bind_j_per_kg_bound),
        "cs2_sat": float(cs2_sat),
        "cs_m_s": float(cs_m_s),
        "K_sat_ev4": float(k_sat_ev4),
        "K_sat_Pa": float(k_sat_pa),
        "healing_length_m": float(ell_0_m),
        "delta_surf_10_90_m": float(delta_surf_10_90_m),
        "sigma_surf_ev3": float(sigma_surf_ev3),
        "sigma_surf_J_m2": float(sigma_surf_j_m2),
        "delta_m2_phi_exact_ev2": float(delta_m2_exact_ev2),
        "delta_m2_phi_nr_ev2": float(delta_m2_nr_ev2),
        "m_phi_eff_ev": float(m_phi_eff_ev),
        "P_max_10T_2eV": float(pmax_10t),
        "EM_transparent_90pct_10T": bool(pmax_10t >= 0.9),
        "R_grav_bulk_m": float(r_grav_bulk_m),
        "M_grav_bulk_kg": float(m_grav_bulk_kg),
        "R_grav_compress_m": float(r_grav_compress_m),
        "R_GR_0p2_m": float(r_gr_0p2_m),
        "M_GR_0p2_kg": float(m_gr_0p2_kg),
        "T_evap_K": float(t_evap_k),
        "T_bec_K": float(t_bec_k),
        "T_bec_over_T_evap": float(t_bec_k / max(t_evap_k, 1e-300)),
        "n_sat_a_core3": float(na3_core),
        "delta_LHY_core": float(delta_lhy_core),
        "quantum_depletion_frac": float(quantum_depletion_frac),
    }


def two_phi_form_factor_b_diff(q_over_m: Any) -> np.ndarray:
    """Subtracted 1-loop 2-phi bubble B_diff(q/m_phi) = 2 - 2*sqrt(1+4/x^2)*arcsinh(x/2)."""
    x = np.asarray(q_over_m, dtype=float)
    small = x < 1e-4
    x_safe = np.where(small, 1.0, x)
    return np.where(
        small,
        -(x ** 2) / 6.0 + (x ** 4) / 60.0,
        2.0 - 2.0 * np.sqrt(1.0 + 4.0 / (x_safe ** 2)) * np.arcsinh(0.5 * x_safe),
    )


def cross_check_baselines() -> dict[str, Any]:
    """Cross-check against read-only baseline JSONs and document baseline caveats."""
    b2_identity_rel_err = abs(DENSITY_EV4_TO_SI * (TESLA_EV_SQUARED ** 2) - 1.0 / MU_ZERO) / (1.0 / MU_ZERO)

    results_dir = REPO_ROOT / "results"
    eft_json = json.loads((results_dir / "model-a-eft-viability.json").read_text(encoding="utf-8"))
    sel_json = json.loads((results_dir / "mana-model-selection.json").read_text(encoding="utf-8"))
    qd_json = json.loads((results_dir / "mana-quantum-d-check.json").read_text(encoding="utf-8"))
    mat_json = json.loads((results_dir / "matter-stability-region.json").read_text(encoding="utf-8"))

    p_ref = ModelAParams(mass_ev=1.0, lam4_phys=1e-2, lambda_cutoff_ev=10.0, lam6=1.0, kappa=0.0)
    sat_ref = saturation_properties(p_ref)
    eos_100 = exact_relativistic_eos(100.0 * sat_ref["rho_sat_ev2"], 1.0, 1e-2, 1e-2)
    b_eff_expected = 1e-2 / 24.0 - (1e-2 ** 2) / 32.0
    assert abs(p_ref.b_eff_ev_m5 - b_eff_expected) < 1e-16

    reported_dm2_90 = float(sel_json["key_results"]["exp009_compatibility"]["delta_m2_90pct_cutoff_eV2"])
    dm2_rel_diff = abs(reported_dm2_90 - DELTA_M2_90_EXACT_EV2) / DELTA_M2_90_EXACT_EV2

    p_1ev = ModelAParams(mass_ev=1.0, lam4_phys=1e-2, lambda_cutoff_ev=10.0, lam6=1.0)
    sat_1ev = saturation_properties(p_1ev)

    hardy_bound_json = float(mat_json["analytic_certificate"]["g_me_upper_bound"])
    qd_att_re = float(qd_json["single_component_1loop"]["attractive_real_total"])

    return {
        "b2_natural_to_SI_rel_err": float(b2_identity_rel_err),
        "reference_xi100_checks": {
            "b_eff": float(p_ref.b_eff_ev_m5),
            "cs2_sat": sat_ref["cs2_sat"],
            "cs2_100rho_sat": float(eos_100["cs2"]),
            "e_bind_over_M": sat_ref["e_bind_over_M"],
            "e_bind_J_per_kg_rest": sat_ref["e_bind_J_per_kg_rest"],
            "baseline_eft_json_b_eff_err": float(eft_json["verification_metrics"]["b_eff_richardson_rel_error"]),
        },
        "si_benchmark_1eV_xi100": {
            "rho_mass_rest_kg_m3": sat_1ev["rho_mass_rest_kg_m3"],
            "u_bind_J_m3": sat_1ev["u_bind_j_m3"],
            "R_GR_0p2_m": sat_1ev["R_GR_0p2_m"],
        },
        "baseline_discrepancies_and_caveats": {
            "em_90pct_cutoff_exact_delta_m2_eV2": float(DELTA_M2_90_EXACT_EV2),
            "em_90pct_cutoff_exact_m_eff2_eV2": float(M_EFF2_90PCT_EXACT_EV2),
            "em_90pct_cutoff_baseline_grid_eV2": reported_dm2_90,
            "em_90pct_cutoff_rel_diff": float(dm2_rel_diff),
            "em_cutoff_root_cause": (
                "mana_potential.py evaluated a 200-point discrete log-grid (delta_m2 in [1e-13, 1e-5]) "
                "and picked the first grid point below 0.9, yielding 5.111433e-8 eV^2 vs exact root 5.087278e-8 eV^2 (0.47% grid step)."
            ),
            "in_medium_mass_shift_caveat": (
                "Exact uniform-condensate shift is Delta m_phi^2 = kappa * rho = kappa * n / (2 * mu_rel), "
                "reducing to kappa * n / (2 * M) only in the NR limit xi >> 1."
            ),
            "gpp_dimless_b_tilde_caveat": (
                "mana_equilibria.py uses 4*pi*G = 1 and b_tilde = 0.2, forcing gravitational Jeans scale "
                "and droplet surface healing scale to O(1) together. In physical Model A, R_grav >> delta_surf "
                "unless M and xi sit near extreme Planck/compact regimes."
            ),
            "harmless_key_typo_mana_equilibria": (
                "mana_equilibria.py stores N=20.0 Gaussian curve under dict key 'E_A_N40' (plot label correctly says N=20)."
            ),
            "quantum_d_1loop_att_re_total": qd_att_re,
            "hardy_g_me_bound": hardy_bound_json,
            "baseline_g_me": float(G_PHI_ME),
        },
    }
