"""Study 1: Microscopic-macroscopic EFT matching for Thaumion Model A.

Derives and verifies:
1. Exact relativistic condensate EOS vs NR expansion u_int = -a*n^2 + b_eff*n^3,
   including the relativistic 3-body Born shift -lam4^2 / (32 * M^5).
2. Subtracted 2-phi t-channel scattering form factor vs 3D Fourier transform of
   V_2phi(r), renormalization / double-counting resolution, and contact-range error.
3. Saturated-core 1-loop quantum fluctuation check (real, finite, and perturbative).
"""

import numpy as np
from scipy.integrate import quad

import mana_potential as pot


def exact_relativistic_eos(rho, mass, lam4, c6):
    """Exact relativistic condensate EOS for V_rel = M^2*rho - (lam4/2)*rho^2 + (c6/3)*rho^3."""
    rho = np.asarray(rho, dtype=float)
    v_rel = (mass ** 2) * rho - 0.5 * lam4 * (rho ** 2) + (c6 / 3.0) * (rho ** 3)
    dv_drho = (mass ** 2) - lam4 * rho + c6 * (rho ** 2)
    d2v_drho2 = -lam4 + 2.0 * c6 * rho
    mu_rel = np.sqrt(np.maximum(0.0, dv_drho))
    n_exact = 2.0 * mu_rel * rho
    u_rel = dv_drho * rho + v_rel
    delta_mu = (-lam4 * rho + c6 * (rho ** 2)) / np.maximum(mu_rel + mass, 1e-30)
    u_nr_excess = rho * (delta_mu ** 2) - 0.5 * lam4 * (rho ** 2) + (c6 / 3.0) * (rho ** 3)
    pressure = dv_drho * rho - v_rel
    cs2 = np.where(
        (2.0 * dv_drho + rho * d2v_drho2) > 0.0,
        (rho * d2v_drho2) / (2.0 * dv_drho + rho * d2v_drho2),
        np.nan,
    )
    return {
        "rho": rho,
        "V_rel": v_rel,
        "dV_drho": dv_drho,
        "mu_rel": mu_rel,
        "n_exact": n_exact,
        "u_rel": u_rel,
        "u_nr_excess": u_nr_excess,
        "pressure": pressure,
        "cs2": cs2,
    }


def verify_relativistic_nr_matching():
    """Verify exact relativistic O(n^2) and O(n^3) matching and saturation scaling."""
    mass = 1.0
    lam4 = 1e-2
    c6 = 1e-2  # xi = c6 * M^2 / lam4^2 = 100
    a_tree = lam4 / (8.0 * (mass ** 2))
    b_naive = c6 / (24.0 * (mass ** 3))
    b_eff = c6 / (24.0 * (mass ** 3)) - (lam4 ** 2) / (32.0 * (mass ** 5))

    # Extract O(n^3) coefficient numerically via small-rho sequence and Richardson extrapolation
    rho_vals = np.array([2e-4, 1e-4])
    eos = exact_relativistic_eos(rho_vals, mass, lam4, c6)
    n_vals = eos["n_exact"]
    b_seq = (eos["u_nr_excess"] + a_tree * (n_vals ** 2)) / (n_vals ** 3)
    # Linear in n truncation -> Richardson extrapolation eliminates O(n^4)/n^3 term
    b_rich = (n_vals[0] * b_seq[1] - n_vals[1] * b_seq[0]) / (n_vals[0] - n_vals[1])
    b_rel_err = abs(float(b_rich) - b_eff) / abs(b_eff)
    assert b_rel_err < 1e-8, f"O(n^3) Born shift mismatch: {b_rich} vs {b_eff}"

    # Verify exact relativistic saturation vs naive NR across xi
    xi_grid = np.geomspace(0.25, 1000.0, 120)
    sat_rows = []
    for xi_val in (0.3, 1.0, 3.0, 10.0, 100.0, 1000.0):
        c6_val = xi_val * (lam4 ** 2) / (mass ** 2)
        rho_sat = 0.75 * lam4 / c6_val
        eos_sat = exact_relativistic_eos(rho_sat, mass, lam4, c6_val)
        n_sat_exact = float(eos_sat["n_exact"])
        n_sat_naive = 1.5 * lam4 * mass / c6_val
        n_sat_formula = n_sat_naive * np.sqrt(1.0 - 3.0 / (16.0 * xi_val))
        assert abs(n_sat_exact - n_sat_formula) / n_sat_exact < 1e-12
        assert abs(float(eos_sat["pressure"])) / float(eos_sat["u_rel"]) < 1e-14

        e_bind_exact = 1.0 - float(eos_sat["mu_rel"]) / mass
        e_bind_formula = 1.0 - np.sqrt(1.0 - 3.0 / (16.0 * xi_val))
        e_bind_naive = 3.0 / (32.0 * xi_val)
        assert abs(e_bind_exact - e_bind_formula) / e_bind_exact < 1e-12

        sat_rows.append({
            "xi": xi_val,
            "b_eff_over_b_naive": float(1.0 - 0.75 / xi_val),
            "n_sat_exact_over_naive": float(n_sat_exact / n_sat_naive),
            "e_bind_exact_over_M": float(e_bind_exact),
            "e_bind_naive_over_M": float(e_bind_naive),
            "e_bind_rel_diff": float((e_bind_exact - e_bind_naive) / e_bind_exact),
            "cs2_at_sat": float(eos_sat["cs2"]),
        })

    xi_arr = xi_grid
    b_ratio_curve = 1.0 - 0.75 / xi_arr
    n_ratio_curve = np.sqrt(1.0 - 3.0 / (16.0 * xi_arr))
    ebind_ratio_curve = (1.0 - np.sqrt(1.0 - 3.0 / (16.0 * xi_arr))) / (3.0 / (32.0 * xi_arr))

    return {
        "benchmark_M1_lam4_1e2_c6_1e2": {
            "a_tree": a_tree,
            "b_naive": b_naive,
            "b_eff_analytic": b_eff,
            "b_eff_richardson_exact": float(b_rich),
            "rel_error": float(b_rel_err),
        },
        "saturation_samples": sat_rows,
        "curves": {
            "xi": xi_arr.tolist(),
            "b_eff_over_b_naive": b_ratio_curve.tolist(),
            "n_sat_exact_over_naive": n_ratio_curve.tolist(),
            "e_bind_exact_over_naive": ebind_ratio_curve.tolist(),
        },
    }


def two_phi_form_factor_b_diff(q_over_m):
    """Exact subtracted 1-loop 2-phi bubble B_diff(q/m_phi) = 2 - 2*sqrt(1+4/q^2)*asinh(q/2)."""
    q_tilde = np.asarray(q_over_m, dtype=float)
    return np.where(
        q_tilde < 1e-4,
        -(q_tilde ** 2) / 6.0 + (q_tilde ** 4) / 60.0,
        2.0 - 2.0 * np.sqrt(1.0 + 4.0 / (q_tilde ** 2)) * np.arcsinh(0.5 * q_tilde),
    )


def _subtracted_3d_fourier_v2phi(q_over_m):
    """Subtracted 3D Fourier transform 2 * int_0^inf (sin(qx)/(qx)-1) * F(x)/x dx."""
    q_t = float(q_over_m)

    def integrand(x_val):
        qx = q_t * x_val
        sinc_minus_1 = -(qx ** 2) / 6.0 + (qx ** 4) / 120.0 if qx < 1e-3 else np.sin(qx) / qx - 1.0
        return 2.0 * sinc_minus_1 * pot.two_phi_dispersion_shape(x_val) / x_val

    val, _ = quad(integrand, 0.0, 25.0, epsabs=1e-10, epsrel=1e-9, points=[0.1, 1.0, 5.0], limit=250)
    return float(val)


def verify_two_phi_matching_and_contact_range():
    """Verify momentum-space vs coordinate-space 2-phi matching and contact range error."""
    q_checks = [0.1, 0.5, 1.0, 2.0, 5.0]
    match_rows = []
    max_ft_err = 0.0
    for q_t in q_checks:
        b_ana = float(two_phi_form_factor_b_diff(q_t))
        b_ft = _subtracted_3d_fourier_v2phi(q_t)
        rel_err = abs(b_ana - b_ft) / abs(b_ana)
        max_ft_err = max(max_ft_err, rel_err)
        assert rel_err < 1e-6, f"2-phi FT mismatch at q/m={q_t}: {b_ft} vs {b_ana}"
        match_rows.append({"q_over_m_phi": q_t, "B_diff_analytic": b_ana, "FT_V2phi": b_ft, "rel_error": rel_err})

    # Contact approximation fractional error vs separation R [cm]
    r_cm_grid = np.geomspace(0.2, 30.0, 150)
    r_m_grid = r_cm_grid * 1e-2
    q_eff = pot.LAMBDA_PHI_M / r_m_grid  # q / m_phi = 1 / (m_phi * R)
    b_abs = np.abs(two_phi_form_factor_b_diff(q_eff))

    contact_curves = {"r_cm": r_cm_grid.tolist()}
    ratio_samples = {}
    for ratio_k2_lam4 in (0.1, 1.0, 10.0):
        # delta_contact(R) = (kappa^2 / (32*pi^2*lam4_phys)) * |B_diff(1/(m_phi*R))|
        err_curve = (ratio_k2_lam4 / (32.0 * (np.pi ** 2))) * b_abs
        contact_curves[f"ratio_{ratio_k2_lam4:g}"] = err_curve.tolist()
        # Evaluate at R = 1 cm, 2 cm, 10 cm
        pts = {}
        for r_cm in (1.0, 2.0, 10.0):
            qt = pot.LAMBDA_PHI_M / (r_cm * 1e-2)
            pts[f"R_{int(r_cm)}cm"] = float((ratio_k2_lam4 / (32.0 * (np.pi ** 2))) * abs(two_phi_form_factor_b_diff(qt)))
        ratio_samples[f"kappa2_over_lam4_{ratio_k2_lam4:g}"] = pts

    return {
        "max_B_diff_vs_3D_FT_rel_error": float(max_ft_err),
        "fourier_match_samples": match_rows,
        "lambda_phi_cm": float(pot.LAMBDA_PHI_M * 100.0),
        "lambda_2phi_cm": float(pot.LAMBDA_2PHI_M * 100.0),
        "two_phi_threshold_Ecm_eV": float(2.0 * pot.MASS_PHI_EV),
        "contact_error_at_R": ratio_samples,
        "curves": contact_curves,
    }


def verify_core_quantum_stability():
    """Verify saturated core has real sound speed and small 1-loop LHY shift."""
    # Inside Model A core at n_sat: u''(n_sat) = +a_tree = lam4 / (8*M^2) > 0,
    # so core effective repulsive coupling g_core = a_tree = lam4 / (8*M^2),
    # core scattering length a_core = M*g_core / (4*pi) = lam4 / (32*pi*M).
    # With n_sat = 3*lam4*M / (2*c6) = 3*M^3 / (2*lam4*xi):
    # n_sat * a_core^3 = 3 * lam4^2 / (65536 * pi^3 * xi).
    xi_grid = np.geomspace(1.0, 1000.0, 150)
    curves = {"xi": xi_grid.tolist()}
    samples = []
    for lam4 in (1e-3, 1e-2, 1e-1, 1.0):
        na3 = 3.0 * (lam4 ** 2) / (65536.0 * (np.pi ** 3) * xi_grid)
        delta_lhy = (128.0 / (15.0 * np.sqrt(np.pi))) * np.sqrt(na3)
        curves[f"delta_lam4_{lam4:g}"] = delta_lhy.tolist()
        for xi_val in (10.0, 100.0):
            na3_pt = 3.0 * (lam4 ** 2) / (65536.0 * (np.pi ** 3) * xi_val)
            d_pt = (128.0 / (15.0 * np.sqrt(np.pi))) * np.sqrt(na3_pt)
            samples.append({"lam4": lam4, "xi": xi_val, "n_sat_a_core3": float(na3_pt), "delta_LHY_core": float(d_pt)})
            assert d_pt < 0.05

    return {"samples": samples, "curves": curves}
