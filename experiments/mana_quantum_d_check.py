"""Audit of Model D quantum stabilization in the Thaumion mana Lagrangian.

Covers:
1. Single-component 1-loop LHY (non-relativistic & relativistic finite-mu).
2. Coupled phi-psi 1-loop radiative stabilization (Model D1) & 3D PDE check.
3. Two-component bosonic mana Petrov-LHY droplets (Model D2) & validity window.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

import conversion_scales as conv
import mana_equilibria as eq

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _lhy_hard_integrand(u, a_coef):
    """Cancellation-free positive LHY integrand for x = u^2 and shift +A."""
    s = np.sqrt(u ** 2 + a_coef)
    return (a_coef ** 3) * (s + 3.0 * u) / (4.0 * ((s + u) ** 3))


def _lhy_soft_high_integrand(u, b_coef):
    """Cancellation-free LHY integrand for u >= sqrt(B) and shift -B."""
    s = np.sqrt(np.maximum(0.0, u ** 2 - b_coef))
    denom = np.where((s + u) > 0.0, s + u, 1.0)
    return -(b_coef ** 3) * (s + 3.0 * u) / (4.0 * (denom ** 3))


def audit_single_component_1loop():
    """Verify exact 1-loop LHY real cancellation and relativistic instability."""
    i_rep, _ = quad(lambda u: _lhy_hard_integrand(u, 1.0), 0.0, np.inf, epsabs=1e-13, epsrel=1e-12, limit=200)
    assert abs(i_rep - 4.0 / 15.0) < 1e-11, f"Repulsive LHY mismatch: {i_rep}"

    # Attractive LHY: split at x = 1 (u = 1)
    i_att_re_low, _ = quad(
        lambda u: 2.0 * (u ** 2) * (-u ** 2 + 0.5) + 0.25,
        0.0,
        1.0,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    i_att_re_high, _ = quad(
        lambda u: _lhy_soft_high_integrand(u, 1.0),
        1.0,
        np.inf,
        epsabs=1e-13,
        epsrel=1e-12,
        limit=300,
    )
    i_att_im, _ = quad(
        lambda u: 2.0 * (u ** 3) * np.sqrt(max(0.0, 1.0 - u ** 2)),
        0.0,
        1.0,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    re_sum = i_att_re_low + i_att_re_high
    assert abs(i_att_re_low - 11.0 / 60.0) < 1e-12
    assert abs(i_att_re_high + 11.0 / 60.0) < 1e-10
    assert abs(re_sum) < 1e-10, f"Attractive real LHY nonzero: {re_sum}"
    assert abs(i_att_im - 4.0 / 15.0) < 1e-12

    # Relativistic finite-mu Bogoliubov dispersion:
    # omega^4 - 2*omega^2*(k^2 + 2*mu^2 - |lam4|*v^2) + k^2*(k^2 - 2*|lam4|*v^2) = 0
    # with mu^2 = 1 - |lam4|*v^2 (M = 1 units).
    rel_cases = []
    k_norm = np.linspace(0.0, 2.2, 160)
    rel_curves = {"k_over_sqrt_2lamv2": k_norm.tolist()}
    for lv2 in (1e-4, 1e-2, 0.1):
        mu2 = 1.0 - lv2
        k_crit = np.sqrt(2.0 * lv2)
        k_vals = k_norm * k_crit
        b_coef = k_vals ** 2 + 2.0 * mu2 - lv2
        c_coef = (k_vals ** 2) * (k_vals ** 2 - 2.0 * lv2)
        disc = np.maximum(0.0, b_coef ** 2 - c_coef)
        omega_minus2 = b_coef - np.sqrt(disc)
        unstable_mask = (k_vals > 0.0) & (k_vals < k_crit)
        assert np.all(omega_minus2[unstable_mask] < 0.0)
        assert np.all(omega_minus2[k_vals > k_crit] > 0.0)
        rel_cases.append({
            "lam4_v2_over_M2": lv2,
            "k_crit_over_M": float(k_crit),
            "min_omega_minus2_over_M2": float(np.min(omega_minus2)),
        })
        rel_curves[f"omega2_lv2_{lv2}"] = (omega_minus2 / max(lv2, 1e-12)).tolist()

    # Relativistic RG/CW crossover scale |psi|_CW / M = exp(8*pi^2 / (5*|lam4|))
    cw_scales = [
        {"abs_lam4": lam, "log10_psi_over_M": float(8.0 * (np.pi ** 2) / (5.0 * lam * np.log(10.0)))}
        for lam in (0.01, 0.1, 0.5, 1.0)
    ]

    # Sample integrand curve for plotting
    x_plot = np.linspace(0.0, 2.5, 250)
    u_plot = np.sqrt(x_plot)
    integrand_rep = _lhy_hard_integrand(u_plot, 1.0)
    integrand_att_re = np.where(
        u_plot <= 1.0,
        2.0 * (u_plot ** 2) * (-u_plot ** 2 + 0.5) + 0.25,
        _lhy_soft_high_integrand(u_plot, 1.0),
    )
    integrand_att_im = np.where(u_plot <= 1.0, 2.0 * (u_plot ** 3) * np.sqrt(np.maximum(0.0, 1.0 - u_plot ** 2)), 0.0)

    return {
        "repulsive_LHY_integral": float(i_rep),
        "exact_4_over_15": float(4.0 / 15.0),
        "attractive_real_low_0_1": float(i_att_re_low),
        "attractive_real_high_1_inf": float(i_att_re_high),
        "attractive_real_total": float(re_sum),
        "attractive_imag_total": float(i_att_im),
        "relativistic_dispersion_cases": rel_cases,
        "relativistic_CW_crossover_scales": cw_scales,
        "curves": {
            "u_sqrt_x": u_plot.tolist(),
            "integrand_rep": integrand_rep.tolist(),
            "integrand_att_re": integrand_att_re.tolist(),
            "integrand_att_im": integrand_att_im.tolist(),
            **rel_curves,
        },
    }


def phi_loop_shape_g(z):
    """Exact renormalized 1-loop phi potential shape g(z) = (1+z)^2 ln(1+z) - z - 1.5 z^2."""
    z = np.asarray(z, dtype=float)
    return np.where(
        z < 1e-4,
        (z ** 3) / 3.0 - (z ** 4) / 12.0 + (z ** 5) / 30.0,
        ((1.0 + z) ** 2) * np.log1p(z) - z - 1.5 * (z ** 2),
    )


def phi_loop_shape_dg(z):
    """First derivative g'(z) = 2(1+z)ln(1+z) - 2z."""
    z = np.asarray(z, dtype=float)
    return np.where(z < 1e-4, z ** 2 - (z ** 3) / 3.0 + (z ** 4) / 6.0, 2.0 * (1.0 + z) * np.log1p(z) - 2.0 * z)


def _phi_loop_cutoff_shape(z_val, cutoff=1e4):
    """Direct 4D Euclidean momentum integral with UV counterterm subtractions."""
    def integrand(y):
        y2p1 = y * y + 1.0
        r = z_val / y2p1
        if r < 1e-3:
            term = (r ** 3) / 3.0 - (r ** 4) / 4.0 + (r ** 5) / 5.0
        else:
            term = np.log1p(r) - r + 0.5 * (r ** 2)
        return 4.0 * (y ** 3) * term

    val, _ = quad(integrand, 0.0, cutoff, epsabs=1e-11, epsrel=1e-9, points=[1.0, 10.0, 100.0], limit=300)
    return float(val)


def _solve_d1_radial_pde(particle_num, r_ratio=2.0, n0_scale=0.5, r_max=18.0, n_grid=700, dtau=0.01):
    """Solve 3D radial PDE for Model D1 (phi-loop radiative stabilization + gravity)."""
    r_grid = np.linspace(0.0, r_max, n_grid + 1)
    dr = r_grid[1] - r_grid[0]
    r_int = r_grid[1:-1]
    u = r_grid * np.exp(-0.5 * (r_grid / 2.2) ** 2)
    u[-1] = 0.0
    u *= np.sqrt(particle_num / (4.0 * np.pi * float(np.trapezoid(u * u, r_grid))))

    kin_diag = 1.0 / (dr ** 2)
    kin_off = -0.5 / (dr ** 2)

    def observables(u_vec):
        u_sq = np.abs(u_vec) ** 2
        n_check = 4.0 * np.pi * float(np.trapezoid(u_sq, r_grid))
        du = np.diff(u_vec) / dr
        e_kin = 2.0 * np.pi * float(np.sum(np.abs(du) ** 2) * dr)
        n_dens = np.zeros_like(r_grid)
        n_dens[1:] = u_sq[1:] / (r_grid[1:] ** 2)
        chi0 = (4.0 * u_vec[1] - u_vec[2]) / (2.0 * dr)
        n_dens[0] = float(np.abs(chi0) ** 2)
        phi_g = eq.solve_spherical_poisson(r_grid, u_sq)
        e_grav = 0.5 * 4.0 * np.pi * float(np.trapezoid(u_sq * phi_g, r_grid))

        z_dens = n_dens / n0_scale
        u_int = -0.5 * (n_dens ** 2) + 0.5 * (n0_scale ** 2) / r_ratio * phi_loop_shape_g(z_dens)
        mu_int = -n_dens + 0.5 * n0_scale / r_ratio * phi_loop_shape_dg(z_dens)
        e_int = 4.0 * np.pi * float(np.trapezoid(u_int * (r_grid ** 2), r_grid))
        w_int = 3.0 * 4.0 * np.pi * float(np.trapezoid((n_dens * mu_int - u_int) * (r_grid ** 2), r_grid))
        virial_res = abs(2.0 * e_kin + e_grav + w_int) / max(e_kin, 1e-12)

        cum_n = np.zeros_like(r_grid)
        cum_n[1:] = 4.0 * np.pi * np.cumsum(0.5 * (u_sq[:-1] + u_sq[1:]) * dr)
        r90 = float(np.interp(0.9 * n_check, cum_n, r_grid))
        return {
            "N": n_check,
            "E_tot": float(e_kin + e_grav + e_int),
            "virial_residual": float(virial_res),
            "n_center": float(n_dens[0]),
            "R_90": r90,
        }

    prev_e = None
    for step in range(9000):
        u_sq = u * u
        n_int = u_sq[1:-1] / (r_int ** 2)
        phi_g = eq.solve_spherical_poisson(r_grid, u_sq)
        v_eff = -n_int + 0.5 * n0_scale / r_ratio * phi_loop_shape_dg(n_int / n0_scale) + phi_g[1:-1]
        diag = 1.0 + dtau * (kin_diag + v_eff)
        off = np.full(len(r_int) - 1, dtau * kin_off)
        u[1:-1] = eq._tridiagonal_solve_interior(diag, off, u[1:-1])
        u *= np.sqrt(particle_num / (4.0 * np.pi * float(np.trapezoid(u * u, r_grid))))
        if step % 30 == 29:
            obs = observables(u)
            if prev_e is not None and abs(obs["E_tot"] - prev_e) < 1e-9 and obs["virial_residual"] < 5e-4:
                return r_grid, u, obs
            prev_e = obs["E_tot"]

    obs = observables(u)
    assert obs["virial_residual"] < 1e-3, f"D1 virial failed: {obs['virial_residual']}"
    return r_grid, u, obs


def _realtime_d1_perturbation(r_grid, u_eq, r_ratio=2.0, n0_scale=0.5, stretch=0.98, dt=0.008, t_end=25.0):
    """Unitary 3D radial perturbation test for Model D1."""
    dr = r_grid[1] - r_grid[0]
    r_int = r_grid[1:-1]
    u_pert = np.interp(r_grid / stretch, r_grid, u_eq, left=0.0, right=0.0) / (stretch ** 1.5)
    norm0 = 4.0 * np.pi * float(np.trapezoid(u_eq ** 2, r_grid))
    norm_p = 4.0 * np.pi * float(np.trapezoid(u_pert ** 2, r_grid))
    u = u_pert.astype(np.complex128) * np.sqrt(norm0 / norm_p)

    kin_diag = 1.0 / (dr ** 2)
    kin_off = -0.5 / (dr ** 2)

    def v_potential(u_vec):
        u_sq = np.abs(u_vec) ** 2
        n_int = u_sq[1:-1] / (r_int ** 2)
        phi_g = eq.solve_spherical_poisson(r_grid, u_sq)
        return -n_int + 0.5 * n0_scale / r_ratio * phi_loop_shape_dg(n_int / n0_scale) + phi_g[1:-1]

    def center_density(u_vec):
        chi0 = (4.0 * u_vec[1] - u_vec[2]) / (2.0 * dr)
        return float(np.abs(chi0) ** 2)

    v_curr = v_potential(u)
    n_steps = int(round(t_end / dt))
    times = []
    ratios = []
    n0_init = center_density(u)

    for step in range(n_steps + 1):
        if step % 25 == 0:
            times.append(step * dt)
            ratios.append(center_density(u) / n0_init)
        if step == n_steps:
            break
        v_pred = v_curr
        for _ in range(2):
            v_mid = 0.5 * (v_curr + v_pred)
            h_diag = kin_diag + v_mid
            rhs = (1.0 - 0.5j * dt * h_diag) * u[1:-1]
            rhs[:-1] += (-0.5j * dt * kin_off) * u[2:-1]
            rhs[1:] += (-0.5j * dt * kin_off) * u[1:-2]
            diag = 1.0 + 0.5j * dt * h_diag
            off = np.full(len(r_int) - 1, 0.5j * dt * kin_off, dtype=np.complex128)
            u_next = u.copy()
            u_next[1:-1] = eq._tridiagonal_solve_interior(diag, off, rhs)
            v_pred = v_potential(u_next)
        u = u_next
        v_curr = v_pred

    norm_f = 4.0 * np.pi * float(np.trapezoid(np.abs(u) ** 2, r_grid))
    return {
        "collapsed": bool(max(ratios) > 10.0),
        "norm_drift": float(abs(norm_f - norm0) / norm0),
        "times": times,
        "n_center_over_initial": ratios,
    }


def audit_coupled_phi_psi_fluctuations():
    """Verify phi-loop radiative potential, saturation window, and 3D D1 droplet."""
    z_checks = [0.1, 1.0, 10.0, 100.0]
    max_cutoff_err = 0.0
    for z_val in z_checks:
        exact = float(phi_loop_shape_g(z_val))
        cutoff_val = _phi_loop_cutoff_shape(z_val, cutoff=1e4)
        rel_err = abs(exact - cutoff_val) / exact
        max_cutoff_err = max(max_cutoff_err, rel_err)
        assert rel_err < 1e-6, f"4D cutoff mismatch at z={z_val}: {rel_err}"

    # Verify small-z cubic Taylor limit g(z) ~ z^3 / 3
    z_tiny = 1e-3
    assert abs(float(phi_loop_shape_g(z_tiny)) - (z_tiny ** 3) / 3.0) / ((z_tiny ** 3) / 3.0) < 1e-3

    # Scan radiative ratio R = 32*pi^2*|lam4|/kappa^2 for Model D1 saturation z_sat
    r_ratios = np.geomspace(0.05, 6.0, 80)
    z_sats = []
    conv_10t = []
    for r_val in r_ratios:
        z_sat = brentq(lambda z: (z * phi_loop_shape_dg(z) - phi_loop_shape_g(z)) / (z ** 2) - r_val, 1e-4, 1e8, xtol=1e-10)
        cs2_factor = -1.0 + np.log1p(z_sat) / r_val
        assert cs2_factor > 0.0
        m_eff = conv.MASS_EV * np.sqrt(1.0 + z_sat)
        max_conv = float(conv.mixing(10.0, mass=m_eff)[3])
        z_sats.append(float(z_sat))
        conv_10t.append(max_conv)

    # Exp-009 90% conversion cutoff occurs at delta_m^2 / m_phi^2 = z_cutoff
    z_grid_fine = np.geomspace(1.0, 2000.0, 400)
    conv_fine = [float(conv.mixing(10.0, mass=conv.MASS_EV * np.sqrt(1.0 + z))[3]) for z in z_grid_fine]
    z_90_ceiling = float(z_grid_fine[np.where(np.array(conv_fine) < 0.9)[0][0]])
    r_90_max = float((z_90_ceiling * phi_loop_shape_dg(z_90_ceiling) - phi_loop_shape_g(z_90_ceiling)) / (z_90_ceiling ** 2))

    # Solve exact 3D Model D1 droplets at R = 2.0, n0 = 0.5 (z_sat = 17.50 << 511)
    z_sat_r2 = float(brentq(lambda z: (z * phi_loop_shape_dg(z) - phi_loop_shape_g(z)) / (z ** 2) - 2.0, 1e-4, 1e6, xtol=1e-12))
    d1_branch = []
    rt_d1 = None
    for n_val in (20.0, 40.0, 80.0):
        rg, ug, obs = _solve_d1_radial_pde(n_val, r_ratio=2.0, n0_scale=0.5)
        assert obs["virial_residual"] < 1e-3
        d1_branch.append(obs)
        if n_val == 40.0:
            rt_d1 = _realtime_d1_perturbation(rg, ug, r_ratio=2.0, n0_scale=0.5, stretch=0.98)
            assert not rt_d1["collapsed"] and rt_d1["norm_drift"] < 1e-4

    # Check kappa < 0 tachyonic instability note: z_c = 1.0 => destabilizing negative potential
    return {
        "max_4d_cutoff_vs_analytic_rel_error": float(max_cutoff_err),
        "z_90pct_EM_conversion_ceiling": z_90_ceiling,
        "R_max_for_90pct_EM_conversion": r_90_max,
        "R2_saturation_z_sat": z_sat_r2,
        "R2_saturation_n_sat": float(0.5 * z_sat_r2),
        "D1_3d_branch_R2": d1_branch,
        "D1_realtime_2pct_N40": rt_d1,
        "curves": {
            "z_plot": np.geomspace(0.05, 50.0, 150).tolist(),
            "g_exact": phi_loop_shape_g(np.geomspace(0.05, 50.0, 150)).tolist(),
            "r_ratios": r_ratios.tolist(),
            "z_sats": z_sats,
            "conv_10t": conv_10t,
        },
    }


def audit_two_component_lhy():
    """Verify two-component Petrov-LHY integrals, droplet window, and 3D stability."""
    etas = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    rows = []
    max_re_err = 0.0
    max_im_err = 0.0

    for eta in etas:
        a_hard = 2.0 + eta
        b_soft = eta
        # Integrate 2-mode dimensionless Bogoliubov energy with x = u^2:
        # Normalized to 1-comp repulsive (A=2 => 16*sqrt(2)/15)
        norm_1comp = 16.0 * np.sqrt(2.0) / 15.0
        i_hard, _ = quad(
            lambda u: _lhy_hard_integrand(u, a_hard),
            0.0,
            np.inf,
            epsabs=1e-13,
            epsrel=1e-12,
            limit=300,
        )
        i_soft_re_low, _ = quad(
            lambda u: 2.0 * (u ** 2) * (-u ** 2 + 0.5 * b_soft) + 0.25 * (b_soft ** 2),
            0.0,
            np.sqrt(b_soft),
            epsabs=1e-14,
            epsrel=1e-13,
        )
        i_soft_re_high, _ = quad(
            lambda u: _lhy_soft_high_integrand(u, b_soft),
            np.sqrt(b_soft),
            np.inf,
            epsabs=1e-13,
            epsrel=1e-12,
            limit=300,
        )
        i_soft_im, _ = quad(
            lambda u: 2.0 * (u ** 3) * np.sqrt(max(0.0, b_soft - u ** 2)),
            0.0,
            np.sqrt(b_soft),
            epsabs=1e-14,
            epsrel=1e-13,
        )
        re_num = (i_hard + i_soft_re_low + i_soft_re_high) / norm_1comp
        im_num = i_soft_im / norm_1comp
        re_ana = (1.0 + 0.5 * eta) ** 2.5
        im_ana = (0.5 * eta) ** 2.5
        re_err = abs(re_num - re_ana) / re_ana
        im_err = abs(im_num - im_ana) / im_ana
        max_re_err = max(max_re_err, re_err)
        max_im_err = max(max_im_err, im_err)
        assert re_err < 1e-10 and im_err < 1e-10

        n_as3 = (25.0 * np.pi / 16384.0) * (eta ** 2) / ((1.0 + 0.5 * eta) ** 5)
        im_over_re = (eta / (2.0 + eta)) ** 2.5
        rows.append({
            "eta": eta,
            "Re_uLHY_over_u0": float(re_ana),
            "Im_uLHY_over_u0": float(im_ana),
            "Im_over_Re": float(im_over_re),
            "n_sat_a_s3": float(n_as3),
        })

    eta_grid = np.geomspace(1e-3, 1.5, 200)
    im_re_curve = (eta_grid / (2.0 + eta_grid)) ** 2.5
    n_as3_curve = (25.0 * np.pi / 16384.0) * (eta_grid ** 2) / ((1.0 + 0.5 * eta_grid) ** 5)

    eta_max_1pct = float(brentq(lambda e: (e / (2.0 + e)) ** 2.5 - 0.01, 0.01, 1.0, xtol=1e-12))
    eta_max_01pct = float(brentq(lambda e: (e / (2.0 + e)) ** 2.5 - 0.001, 0.01, 1.0, xtol=1e-12))

    # Real-time 3D Petrov-LHY (Model D2) equilibrium & 2% compression check using mana_equilibria
    d2_eq = eq.solve_ground_state_imaginary_time(
        40.0, b_tilde=0.0, gamma_g=1.0, c_lhy=0.4, r_max=16.0, n_grid=600, r_init=2.0, dtau=0.01, max_steps=10000
    )
    assert d2_eq["converged"] and d2_eq["virial_residual"] < 1e-3
    rt_d2 = eq.run_realtime_perturbation(
        d2_eq["r_grid"], d2_eq["u"], stretch=0.98, b_tilde=0.0, gamma_g=1.0, c_lhy=0.4, dt=0.006, t_end=25.0
    )
    assert not rt_d2["collapsed"] and rt_d2["norm_drift"] < 1e-4

    return {
        "max_Re_LHY_integral_rel_error": float(max_re_err),
        "max_Im_LHY_integral_rel_error": float(max_im_err),
        "eta_max_for_Im_over_Re_1pct": eta_max_1pct,
        "eta_max_for_Im_over_Re_01pct": eta_max_01pct,
        "samples": rows,
        "D2_3d_N40_virial_residual": float(d2_eq["virial_residual"]),
        "D2_3d_N40_n_center": float(d2_eq["n_center"]),
        "D2_3d_N40_R90": float(d2_eq["R_90"]),
        "D2_realtime_2pct_N40": rt_d2,
        "curves": {
            "eta": eta_grid.tolist(),
            "Im_over_Re": im_re_curve.tolist(),
            "n_sat_a_s3": n_as3_curve.tolist(),
        },
    }


def _plot_audit(r1, r_phi, r_2c, out_dir):
    """Generate 2x3 summary figure quantum_d_audit.png."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.0), constrained_layout=True)

    c1 = r1["curves"]
    u_vals = np.array(c1["u_sqrt_x"])
    axes[0, 0].plot(u_vals, c1["integrand_rep"], label=r"Repulsive $g>0$ (sum=4/15)", linewidth=2.0)
    axes[0, 0].plot(u_vals, c1["integrand_att_re"], "--", label=r"Attractive $g<0$ Re (+11/60-11/60=0)", linewidth=1.8)
    axes[0, 0].plot(u_vals, c1["integrand_att_im"], ":", label=r"Attractive $g<0$ Im (sum=4/15)", linewidth=2.2)
    axes[0, 0].axhline(0.0, color="gray", linewidth=0.9)
    axes[0, 0].set(xlabel=r"$\sqrt{x} = k / \sqrt{4M|g|n}$", ylabel="LHY integrand", title="1-comp LHY: Re cancels identically")
    axes[0, 0].legend(fontsize=7.8)

    k_norm = np.array(c1["k_over_sqrt_2lamv2"])
    for lv2 in (1e-4, 1e-2, 0.1):
        axes[0, 1].plot(k_norm, c1[f"omega2_lv2_{lv2}"], label=rf"$|\lambda_4|v^2/M^2={lv2:g}$", linewidth=1.9)
    axes[0, 1].axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    axes[0, 1].axvline(1.0, color="tab:red", linestyle=":", linewidth=1.2)
    axes[0, 1].set(xlabel=r"$k / \sqrt{2|\lambda_4|v^2}$", ylabel=r"$\omega_-^2 / (|\lambda_4|v^2)$", title="Relativistic Bogoliubov instability persists", ylim=(-1.2, 4.0))
    axes[0, 1].legend(fontsize=8.2)

    cp = r_phi["curves"]
    z_p = np.array(cp["z_plot"])
    for r_val in (2.0, 4.0):
        e_per_z = -0.5 * z_p + 0.5 / r_val * phi_loop_shape_g(z_p) / z_p
        axes[0, 2].semilogx(z_p, e_per_z, label=f"Model D1 (R={r_val:g})", linewidth=2.0)
    axes[0, 2].axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    axes[0, 2].set(xlabel=r"$z = \kappa n / (2 M m_\phi^2)$", ylabel="Dimensionless energy per mana e(z)", title="Coupled phi-loop radiative saturation (Model D1)", ylim=(-6.0, 4.0))
    axes[0, 2].legend(fontsize=8.5)

    axes[1, 0].loglog(cp["r_ratios"], cp["z_sats"], label=r"Equilibrium $z_{\mathrm{sat}}(R)$", linewidth=2.2)
    axes[1, 0].axhline(r_phi["z_90pct_EM_conversion_ceiling"], color="tab:red", linestyle="--", label=f"Exp-009 90% EM limit (z={r_phi['z_90pct_EM_conversion_ceiling']:.0f})")
    axes[1, 0].axvline(r_phi["R_max_for_90pct_EM_conversion"], color="tab:red", linestyle=":", label=f"R_max = {r_phi['R_max_for_90pct_EM_conversion']:.2f}")
    axes[1, 0].set(xlabel=r"Radiative ratio $R = 32\pi^2 |\lambda_4| / \kappa^2$", ylabel=r"Saturation density ratio $z_{\mathrm{sat}}$", title="Model D1 EM-conversion compatibility window")
    axes[1, 0].legend(fontsize=8.0)

    c2 = r_2c["curves"]
    axes[1, 1].loglog(c2["eta"], c2["Im_over_Re"], label=r"$|\mathrm{Im}\,u_{\mathrm{LHY}}| / \mathrm{Re}\,u_{\mathrm{LHY}}$", linewidth=2.1)
    axes[1, 1].loglog(c2["eta"], c2["n_sat_a_s3"], "--", label=r"Diluteness $n_{\mathrm{sat}} a_s^3$", linewidth=2.1)
    axes[1, 1].axhline(0.01, color="gray", linestyle=":", label="1% validity ceiling")
    axes[1, 1].axvline(r_2c["eta_max_for_Im_over_Re_1pct"], color="tab:green", linestyle="--", label=rf"$\eta_{{\max}}={r_2c['eta_max_for_Im_over_Re_1pct']:.3f}$")
    axes[1, 1].set(xlabel=r"Asymmetry $\eta = |\delta g| / g$", ylabel="Dimensionless ratio", title="Model D2 (2-comp Petrov LHY) validity window")
    axes[1, 1].legend(fontsize=8.0)

    rt1 = r_phi["D1_realtime_2pct_N40"]
    rt2 = r_2c["D2_realtime_2pct_N40"]
    axes[1, 2].plot(rt1["times"], rt1["n_center_over_initial"], label="Model D1 (phi-loop, N=40)", linewidth=2.0)
    axes[1, 2].plot(rt2["times"], rt2["n_center_over_initial"], "--", label="Model D2 (2-comp LHY, N=40)", linewidth=2.0)
    axes[1, 2].set(xlabel="Real time t", ylabel="n(0, t) / n(0, 0)", title="3D supercritical stability under 2% compression", ylim=(0.85, 1.15))
    axes[1, 2].legend(fontsize=8.5)

    fig.savefig(out_dir / "quantum_d_audit.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    r1 = audit_single_component_1loop()
    r_phi = audit_coupled_phi_psi_fluctuations()
    r_2c = audit_two_component_lhy()
    _plot_audit(r1, r_phi, r_2c, args.output)

    versions = {
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "scipy": importlib.metadata.version("scipy"),
        "matplotlib": importlib.metadata.version("matplotlib"),
    }
    (args.output / "environment.txt").write_text(
        "\n".join(f"{k}=={v}" for k, v in versions.items()) + "\n", encoding="utf-8"
    )
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    result = {
        "date_local": "2026-12-03",
        "script_sha256": script_sha,
        "versions": versions,
        "single_component_1loop": {k: v for k, v in r1.items() if k != "curves"},
        "coupled_phi_psi_D1": {k: v for k, v in r_phi.items() if k != "curves"},
        "two_component_petrov_D2": {k: v for k, v in r_2c.items() if k != "curves"},
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
