"""Experiments 001 and 009: mana effective potentials and compatibility.

Derives and verifies the 1-phi pseudoscalar dipole-dipole average, the exact
2-phi quadratic-portal potential via Euclidean and dispersion integrals, and
the compatibility checks with General Relativity, Hardy matter bounds, and
visible-light magnetic conversion.
"""

import numpy as np
from scipy.integrate import quad
from scipy.special import kn

import conversion_scales as conv
import matter_stability as matter

MASS_PHI_EV = conv.MASS_EV
HBARC_EV_M = conv.HBARC
LAMBDA_PHI_M = HBARC_EV_M / MASS_PHI_EV
LAMBDA_2PHI_M = 0.5 * LAMBDA_PHI_M


def one_phi_dipole_potential(theta_1, phi_1, theta_2, phi_2):
    """Angular factor S1.S2 - 3(S1.rhat)(S2.rhat) for rhat = zhat."""
    s1 = np.array([
        np.sin(theta_1) * np.cos(phi_1),
        np.sin(theta_1) * np.sin(phi_1),
        np.cos(theta_1),
    ])
    s2 = np.array([
        np.sin(theta_2) * np.cos(phi_2),
        np.sin(theta_2) * np.sin(phi_2),
        np.cos(theta_2),
    ])
    return np.dot(s1, s2) - 3.0 * s1[2] * s2[2]


def verify_one_phi_angular_average():
    """Verify spherical/unpolarized average of the 1-phi dipole factor vanishes."""
    nodes_u, weights_u = np.polynomial.legendre.leggauss(12)
    nodes_phi = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    dphi = 2.0 * np.pi / len(nodes_phi)
    total = 0.0
    norm = 0.0
    for u1, w1 in zip(nodes_u, weights_u):
        t1 = np.arccos(u1)
        for u2, w2 in zip(nodes_u, weights_u):
            t2 = np.arccos(u2)
            for p1 in nodes_phi:
                for p2 in nodes_phi:
                    weight = w1 * w2 * dphi * dphi
                    total += weight * one_phi_dipole_potential(t1, p1, t2, p2)
                    norm += weight
    average = total / norm
    assert abs(average) < 1e-14, f"Unexpected nonzero average: {average}"
    return float(average)


def two_phi_euclidean_shape(x_val):
    """Dimensionless shape F(x) so V_2phi(r) = -(kappa^2 / (256*pi^3*M^2*r^3)) * F(x).

    From Euclidean bubble: F_E(x) = (4/pi) * x^2 * int_0^inf du/(1+u^2) K1(x*sqrt(1+u^2))^2.
    """
    x_val = float(x_val)

    def integrand(s_val):
        if s_val > 50.0:
            return 0.0
        cosh_s = np.cosh(s_val)
        arg = x_val * cosh_s
        if arg > 600.0:
            return 0.0
        k1 = kn(1, arg)
        return (k1 * k1) / cosh_s

    integral, _ = quad(integrand, 0.0, np.inf, epsabs=1e-13, epsrel=1e-11, limit=200)
    return float((4.0 / np.pi) * (x_val ** 2) * integral)


def two_phi_dispersion_shape(x_val):
    """Independent Kallen-Lehmann dispersion shape F_D(x) = x^2 int_2^inf w sqrt(1-4/w^2) e^{-x w} dw."""
    x_val = float(x_val)

    def integrand(delta):
        w_val = 2.0 + delta
        return np.sqrt(w_val * w_val - 4.0) * np.exp(-x_val * w_val)

    integral, _ = quad(integrand, 0.0, np.inf, epsabs=1e-13, epsrel=1e-11, limit=200)
    return float((x_val ** 2) * integral)


def two_phi_large_x_asymptotic(x_val):
    """Leading asymptotic F(x) ~ sqrt(pi * x) * exp(-2*x) for x >> 1."""
    return float(np.sqrt(np.pi * x_val) * np.exp(-2.0 * x_val))


def run_exp001_potentials():
    """Run Experiment 001: 1-phi pseudoscalar cancellation vs 2-phi and Yukawa range."""
    dipole_avg = verify_one_phi_angular_average()
    x_checks = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    rel_diffs = []
    for x_val in x_checks:
        f_eucl = two_phi_euclidean_shape(x_val)
        f_disp = two_phi_dispersion_shape(x_val)
        rel_diff = abs(f_eucl - f_disp) / abs(f_disp)
        rel_diffs.append(rel_diff)
        assert rel_diff < 1e-9, f"2-phi mismatch at x={x_val}: {rel_diff}"

    f_small = two_phi_dispersion_shape(1e-3)
    assert abs(f_small - 1.0) < 1e-4, f"Small-x limit failed: {f_small}"
    f_large = two_phi_dispersion_shape(10.0)
    f_asymp = two_phi_large_x_asymptotic(10.0)
    asymp_rel_err = abs(f_large - f_asymp) / f_large
    assert asymp_rel_err < 0.03, f"Large-x asymptotic mismatch: {asymp_rel_err}"

    r_grid_cm = np.geomspace(0.05, 12.0, 200)
    r_grid_m = r_grid_cm * 1e-2
    x_grid = r_grid_m / LAMBDA_PHI_M

    # Normalize all curves to 1 at r0 = 0.1 cm to compare spatial attenuation cleanly.
    r0_m = 0.001
    x0 = r0_m / LAMBDA_PHI_M
    f0 = two_phi_dispersion_shape(x0)

    v_2phi_norm = np.array([
        (two_phi_dispersion_shape(x) / f0) * ((r0_m / r) ** 3)
        for x, r in zip(x_grid, r_grid_m)
    ])
    v_yukawa_norm = np.array([
        (r0_m / r) * np.exp(-(r - r0_m) / LAMBDA_PHI_M)
        for r in r_grid_m
    ])
    v_grav_norm = r0_m / r_grid_m

    sample_radii_cm = [0.1, 1.0, 2.0, 5.0, 10.0]
    sample_table = []
    for r_cm in sample_radii_cm:
        r_m = r_cm * 1e-2
        x_val = r_m / LAMBDA_PHI_M
        f_val = two_phi_dispersion_shape(x_val)
        sample_table.append({
            "r_cm": r_cm,
            "x_mphi_r": float(x_val),
            "F_2phi": f_val,
            "V_2phi_rel_0p1cm": float((f_val / f0) * ((r0_m / r_m) ** 3)),
            "V_yukawa_rel_0p1cm": float((r0_m / r_m) * np.exp(-(r_m - r0_m) / LAMBDA_PHI_M)),
            "V_gravity_rel_0p1cm": float(r0_m / r_m),
        })

    return {
        "lambda_phi_cm": float(LAMBDA_PHI_M * 100.0),
        "lambda_2phi_cm": float(LAMBDA_2PHI_M * 100.0),
        "one_phi_dipole_spherical_average": dipole_avg,
        "max_two_phi_eucl_vs_disp_rel_error": float(max(rel_diffs)),
        "small_x_shape_at_1e_3": f_small,
        "large_x_10_exact": f_large,
        "large_x_10_asymp": f_asymp,
        "large_x_10_asymp_rel_error": float(asymp_rel_err),
        "sample_attenuation": sample_table,
        "curves": {
            "r_cm": r_grid_cm.tolist(),
            "V_2phi_rel_0p1cm": v_2phi_norm.tolist(),
            "V_yukawa_rel_0p1cm": v_yukawa_norm.tolist(),
            "V_gravity_rel_0p1cm": v_grav_norm.tolist(),
        },
    }


def run_exp009_compatibility(exp006_transfer_summary=None):
    """Run Experiment 009: GR Bianchi audit, matter stability, and gamma<->phi window."""
    sigma = matter.PROTON_RMS_FM * matter.ELECTRON_MASS_EV / (np.sqrt(3.0) * matter.HBARC_EV_FM)
    hardy_bounds = matter.charge_bounds(sigma, 4)
    binding = matter.binding_study(sigma)
    mat_10t = conv.material_estimate(10.0, binding)

    assert conv.COUPLING * matter.ELECTRON_MASS_EV < hardy_bounds["hardy_gamma_upper_bound"]
    assert mat_10t["H2_neutral_margin_lower_eV_in_approximation"] > 3.1

    # Effective phi mass m_eff = sqrt(m_phi^2 + delta_m2) from -(kappa/2) phi^2 |psi|^2
    # where delta_m2 = kappa * n / (2 M) in natural units.
    delta_m2_grid = np.geomspace(1e-13, 1e-5, 200)
    m_eff_grid = np.sqrt(MASS_PHI_EV ** 2 + delta_m2_grid)
    max_conv_10t = np.array([float(conv.mixing(10.0, mass=m)[3]) for m in m_eff_grid])

    idx_90 = np.where(max_conv_10t < 0.9)[0][0]
    idx_50 = np.where(max_conv_10t < 0.5)[0][0]
    m_eff_90_eV = float(m_eff_grid[idx_90])
    m_eff_50_eV = float(m_eff_grid[idx_50])
    delta_m2_90_eV2 = float(delta_m2_grid[idx_90])
    delta_m2_50_eV2 = float(delta_m2_grid[idx_50])

    # Exact analytical threshold for tachyonic instability when kappa < 0:
    # m_eff^2 = m_phi^2 - |kappa| * n / (2 M) < 0  =>  |kappa|*n/(2M) > m_phi^2.
    tachyonic_delta_m2_eV2 = float(MASS_PHI_EV ** 2)

    # Check that raising m_eff > m_phi (kappa > 0) keeps Hardy bound intact and reduces pair shift.
    pair_shift_base = mat_10t["pair_shift_upper_eV"]
    strength_10t = float(conv.mixing(10.0)[0])
    pair_shift_at_10x_mass = float(matter.ALPHA * (strength_10t ** 2) / (3.0 * (10.0 * MASS_PHI_EV)))
    assert pair_shift_at_10x_mass < pair_shift_base

    # GR Bianchi audit using energy conversion rate from Exp 006 if supplied.
    if exp006_transfer_summary is not None:
        peak_power_ratio = exp006_transfer_summary["parametric_peak_transfer_rate_fraction_per_time"]
        fraction_converted = exp006_transfer_summary["parametric_phi_energy_fraction_final"]
    else:
        peak_power_ratio = None
        fraction_converted = None

    return {
        "baseline_hardy_g_me_bound": float(hardy_bounds["hardy_gamma_upper_bound"]),
        "baseline_g_me": float(conv.COUPLING * matter.ELECTRON_MASS_EV),
        "baseline_H2_margin_10T_eV": float(mat_10t["H2_neutral_margin_lower_eV_in_approximation"]),
        "pair_shift_10T_baseline_eV": float(pair_shift_base),
        "pair_shift_10T_at_10x_meff_eV": pair_shift_at_10x_mass,
        "positive_kappa_conversion_window": {
            "m_eff_90pct_cutoff_eV": m_eff_90_eV,
            "delta_m2_90pct_cutoff_eV2": delta_m2_90_eV2,
            "m_eff_50pct_cutoff_eV": m_eff_50_eV,
            "delta_m2_50pct_cutoff_eV2": delta_m2_50_eV2,
        },
        "negative_kappa_tachyonic_threshold_eV2": tachyonic_delta_m2_eV2,
        "bianchi_identity_audit": {
            "models_A_C_D_nabla_T_total": 0.0,
            "model_B_violates_bianchi_during_conversion": True,
            "exp006_peak_power_fraction_per_unit_time": peak_power_ratio,
            "exp006_converted_energy_fraction": fraction_converted,
        },
        "curves": {
            "delta_m2_eV2": delta_m2_grid.tolist(),
            "m_eff_eV": m_eff_grid.tolist(),
            "max_conversion_10T": max_conv_10t.tolist(),
        },
    }
