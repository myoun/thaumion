"""R1.2: Equation of state, bulk modulus, sound speed, 1D planar interface BVP,
3D radial Q-ball & GPP soliton branch down to R_min/N_min, gravitational crossover,
and static phase / finite-T / many-body bounds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import brentq

from . import model_a_physics as mp


def verify_eos_thermodynamic_identities() -> dict[str, Any]:
    """Verify exact relativistic EOS identities, finite-difference c_s^2 & K, and phase boundaries."""
    mass = 1.0
    lam4 = 0.2
    phase_rows = []
    for xi in (0.12, 0.21, 0.50, 2.0, 100.0):
        c6 = xi * (lam4 ** 2) / (mass ** 2)
        rho_grid = np.linspace(0.0, 2.5 * lam4 / c6, 3000)
        eos = mp.exact_relativistic_eos(rho_grid, mass, lam4, c6)
        v_min = float(np.min(eos["V_rel"]))
        dv_min = float(np.min(eos["dV_drho"]))
        if xi < 3.0 / 16.0:
            phase = "false_vacuum"
            assert v_min < 0.0
        elif xi < 0.25:
            phase = "global_stable_with_q0_local_minimum"
            assert v_min >= 0.0 and dv_min < 0.0
        else:
            phase = "strictly_monotonic_stable"
            assert v_min >= 0.0 and dv_min > 0.0
        phase_rows.append({"xi": xi, "min_V_rel": v_min, "min_dV_drho": dv_min, "phase": phase})

    max_cs2_err = 0.0
    max_k_err = 0.0
    max_id_err = 0.0
    eos_samples = []
    for xi in (0.3, 1.0, 10.0, 100.0):
        c6 = xi * (lam4 ** 2) / (mass ** 2)
        rho_sat = 0.75 * lam4 / c6
        for mult in (1.0, 2.0, 10.0, 100.0):
            rho0 = mult * rho_sat
            eps = 1e-5 * rho0
            ep = mp.exact_relativistic_eos(rho0 + eps, mass, lam4, c6)
            em = mp.exact_relativistic_eos(rho0 - eps, mass, lam4, c6)
            e0 = mp.exact_relativistic_eos(rho0, mass, lam4, c6)

            # Identity u - P = 2 * V_rel
            id_err = abs(float(e0["u_rel"] - e0["pressure"] - 2.0 * e0["V_rel"])) / float(e0["u_rel"])
            max_id_err = max(max_id_err, id_err)
            assert id_err < 1e-13

            # c_s^2 = dP / du
            cs2_fd = float((ep["pressure"] - em["pressure"]) / (ep["u_rel"] - em["u_rel"]))
            cs2_ana = float(e0["cs2"])
            cs2_err = abs(cs2_fd - cs2_ana) / max(abs(cs2_ana), 1e-12)
            max_cs2_err = max(max_cs2_err, cs2_err)
            assert cs2_err < 1e-7
            assert 0.0 < cs2_ana < 1.0

            # Bulk modulus K = n * (dP / dn) = (u + P) * c_s^2
            k_fd = float(e0["n_exact"] * (ep["pressure"] - em["pressure"]) / (ep["n_exact"] - em["n_exact"]))
            k_ana = float(e0["K_thermo"])
            k_err = abs(k_fd - k_ana) / max(abs(k_ana), 1e-12)
            max_k_err = max(max_k_err, k_err)
            assert k_err < 1e-7

            if mult in (1.0, 10.0):
                eos_samples.append({
                    "xi": xi,
                    "rho_over_rho_sat": mult,
                    "cs2_rel": cs2_ana,
                    "K_over_u_plus_P": float(k_ana / (e0["u_rel"] + e0["pressure"])),
                    "cs2_fd_rel_err": cs2_err,
                    "K_fd_rel_err": k_err,
                })

    return {
        "vacuum_phases": phase_rows,
        "max_u_minus_P_identity_rel_err": float(max_id_err),
        "max_cs2_fd_rel_err": float(max_cs2_err),
        "max_bulk_modulus_fd_rel_err": float(max_k_err),
        "eos_samples": eos_samples,
    }


def solve_1d_planar_interface(xi: float = 10.0, mass: float = 1.0, lam4: float = 0.05, n_mesh: int = 400) -> dict[str, Any]:
    """Solve 1D planar liquid-vacuum interface BVP for both relativistic field f(x) and NR chi(x).

    Relativistic ODE (psi = e^{-i mu_sat t} f(x)):
        f''(x) = (M^2 - mu_sat^2) f - lam4 f^3 + c6 f^5
        f(-inf) = f_sat,  f(+inf) = 0.
    Exact analytical kink:
        rho(x) = f(x)^2 = rho_sat / (1 + exp(2 x / ell_0)),  ell_0 = 4 sqrt(c6) / (sqrt(3) lam4).
    """
    c6 = xi * (lam4 ** 2) / (mass ** 2)
    rho_sat = 0.75 * lam4 / c6
    f_sat = math.sqrt(rho_sat)
    # Exact cancellation-free M^2 - mu_sat^2 = 3*lam4^2 / (16*c6)
    m2_minus_musat2 = 3.0 * (lam4 ** 2) / (16.0 * c6)

    ell_0 = 4.0 * math.sqrt(c6) / (math.sqrt(3.0) * lam4)
    # Solve in dimensionless kink coordinates s = x/ell_0, u(s) = f(x)/f_sat so O(1) tolerance
    # holds uniformly for all xi (including xi >= 1e4 where f_sat ~ xi^-1/2 and ell_0 ~ xi^1/2).
    half_s = 12.0
    n_half = max(100, n_mesh // 2)
    s_left = np.linspace(-half_s, 0.0, n_half)
    s_right = np.linspace(0.0, half_s, n_half)
    u_mid = 1.0 / math.sqrt(2.0)

    def _guess_dimless(sv):
        uv2 = 1.0 / (1.0 + np.exp(2.0 * sv))
        uv = np.sqrt(uv2)
        duv = -uv * (1.0 - uv2)
        return np.vstack([uv, duv])

    def ode_dimless(_s, y):
        uv, duv = y
        dduv = uv - 4.0 * (uv ** 3) + 3.0 * (uv ** 5)
        return np.vstack([duv, dduv])

    sol_l = solve_bvp(
        ode_dimless,
        lambda ya, yb: np.array([ya[1] + 2.0 * (1.0 - ya[0]), yb[0] - u_mid]),
        s_left,
        _guess_dimless(s_left),
        tol=1e-10,
        max_nodes=10000,
    )
    sol_r = solve_bvp(
        ode_dimless,
        lambda ya, yb: np.array([ya[0] - u_mid, yb[1] + yb[0]]),
        s_right,
        _guess_dimless(s_right),
        tol=1e-10,
        max_nodes=10000,
    )
    assert sol_l.success and sol_r.success, f"1D relativistic interface BVP failed for xi={xi}: {sol_l.message} / {sol_r.message}"

    s_eval_l = np.linspace(-half_s, 0.0, 2 * n_mesh + 1)
    s_eval_r = np.linspace(0.0, half_s, 2 * n_mesh + 1)
    yl = sol_l.sol(s_eval_l)
    yr = sol_r.sol(s_eval_r)
    s_eval = np.concatenate([s_eval_l[:-1], s_eval_r])
    x_eval = ell_0 * s_eval
    f_num = f_sat * np.concatenate([yl[0, :-1], yr[0]])
    df_num = (f_sat / ell_0) * np.concatenate([yl[1, :-1], yr[1]])
    rho_num = f_num ** 2

    # Compare profile to exact kink
    rho_ref = rho_sat / (1.0 + np.exp(2.0 * x_eval / ell_0))
    profile_max_rel_err = float(np.max(np.abs(rho_num - rho_ref)) / rho_sat)

    # Surface tension integral using exact cancellation-free identity V_rel(rho) - mu_sat^2*rho = (c6/3)*rho*(rho - rho_sat)^2
    v_minus_musat2_rho = (c6 / 3.0) * rho_num * ((rho_num - rho_sat) ** 2)
    omega_dens = (df_num ** 2) + v_minus_musat2_rho
    sigma_grand = float(np.trapezoid(omega_dens, x_eval))
    sigma_virial_psi = float(2.0 * np.trapezoid(df_num ** 2, x_eval))
    # Equivalent NR-normalized field chi_from_psi = sqrt(2*M) * f(x) => (1/M) int (chi')^2 dx
    chi_from_psi_deriv = math.sqrt(2.0 * mass) * df_num
    sigma_virial_chi_norm = float((1.0 / mass) * np.trapezoid(chi_from_psi_deriv ** 2, x_eval))
    sigma_analytic = (3.0 * math.sqrt(3.0) / 32.0) * (lam4 ** 2) / (c6 ** 1.5)

    virial_rel_err = abs(sigma_grand - sigma_virial_psi) / sigma_analytic
    analytic_rel_err = abs(sigma_grand - sigma_analytic) / sigma_analytic
    assert virial_rel_err < 1e-8
    assert analytic_rel_err < 1e-7
    assert abs(sigma_virial_psi - sigma_virial_chi_norm) / sigma_analytic < 1e-13

    # 10% - 90% thickness of density rho(x)
    x_90 = float(np.interp(0.9 * rho_sat, rho_num[::-1], x_eval[::-1]))
    x_10 = float(np.interp(0.1 * rho_sat, rho_num[::-1], x_eval[::-1]))
    delta_surf_num = x_10 - x_90
    delta_surf_exact = ell_0 * math.log(9.0)

    # Pure NR GP BVP using b_eff (for comparison with relativistic)
    a_tree = lam4 / (8.0 * (mass ** 2))
    b_eff = c6 / (24.0 * (mass ** 3)) - (lam4 ** 2) / (32.0 * (mass ** 5))
    if b_eff > 0.0:
        n_sat_nr = a_tree / (2.0 * b_eff)
        chi_sat_nr = math.sqrt(n_sat_nr)
        mu_nr_sat = -(a_tree ** 2) / (4.0 * b_eff)
        ell_nr = 1.0 / math.sqrt(2.0 * mass * abs(mu_nr_sat))
        sigma_nr_analytic = math.sqrt(2.0 / mass) * (a_tree ** 2.5) / (8.0 * (b_eff ** 2)) if False else None
        # Exact NR 1D kink with u_int = -a n^2 + b n^3:
        # (1/(2M)) chi'^2 = u_int(chi^2) - mu_nr chi^2 = b_eff chi^2 (chi^2 - n_sat_nr)^2
        # => chi' = -sqrt(2*M*b_eff) chi (n_sat_nr - chi^2)
        # => sigma_nr = (1/M) int (chi')^2 dx = sqrt(2*b_eff/M) * n_sat_nr^2 / 2 = sqrt(b_eff/(2M)) * (a/(2 b_eff))^2
        # sigma_nr = (1/M) int_{-inf}^{inf} (chi')^2 dx = (1/M) int_0^{chi_sat} |chi'| dchi
        # = (1/(2M)) sqrt(2*M*b_eff) int_0^{n_sat} (n_sat - n) dn = sqrt(b_eff/(8M)) * n_sat_nr^2
        sigma_nr_exact = math.sqrt(b_eff / (8.0 * mass)) * (n_sat_nr ** 2)

        def ode_nr(_x, y):
            c_v, dc_v = y
            ddc = 2.0 * mass * (-2.0 * a_tree * (c_v ** 3) + 3.0 * b_eff * (c_v ** 5) - mu_nr_sat * c_v)
            return np.vstack([dc_v, ddc])

        def _guess_nr(xv):
            cg = chi_sat_nr / np.sqrt(1.0 + np.exp(2.0 * xv / ell_nr))
            dcg = -math.sqrt(2.0 * mass * b_eff) * cg * (n_sat_nr - cg ** 2)
            return np.vstack([cg, dcg])

        sol_nr_l = solve_bvp(
            ode_dimless,
            lambda ya, yb: np.array([ya[1] + 2.0 * (1.0 - ya[0]), yb[0] - u_mid]),
            s_left,
            _guess_dimless(s_left),
            tol=1e-10,
            max_nodes=10000,
        )
        sol_nr_r = solve_bvp(
            ode_dimless,
            lambda ya, yb: np.array([ya[0] - u_mid, yb[1] + yb[0]]),
            s_right,
            _guess_dimless(s_right),
            tol=1e-10,
            max_nodes=10000,
        )
        assert sol_nr_l.success and sol_nr_r.success
        ynl = sol_nr_l.sol(s_eval_l)
        ynr = sol_nr_r.sol(s_eval_r)
        x_nr_eval = ell_nr * s_eval
        dchi_nr_eval = (chi_sat_nr / ell_nr) * np.concatenate([ynl[1, :-1], ynr[1]])
        sigma_nr_num = float((1.0 / mass) * np.trapezoid(dchi_nr_eval ** 2, x_nr_eval))
        assert abs(sigma_nr_num - sigma_nr_exact) / sigma_nr_exact < 1e-7
    else:
        sigma_nr_num = float("nan")
        sigma_nr_exact = float("nan")

    return {
        "xi": float(xi),
        "ell_0_analytic": float(ell_0),
        "delta_surf_10_90_num": float(delta_surf_num),
        "delta_surf_10_90_exact": float(delta_surf_exact),
        "profile_max_rel_err": float(profile_max_rel_err),
        "sigma_grand_integral": float(sigma_grand),
        "sigma_virial_psi": float(sigma_virial_psi),
        "sigma_virial_chi_norm": float(sigma_virial_chi_norm),
        "sigma_analytic": float(sigma_analytic),
        "sigma_virial_rel_err": float(virial_rel_err),
        "sigma_analytic_rel_err": float(analytic_rel_err),
        "sigma_nr_b_eff_num": float(sigma_nr_num),
        "sigma_nr_b_eff_exact": float(sigma_nr_exact),
        "sigma_rel_vs_nr_diff_pct": float(abs(sigma_grand - sigma_nr_num) / sigma_grand * 100.0) if np.isfinite(sigma_nr_num) else float("nan"),
        "x_eval": x_eval,
        "rho_over_rho_sat": rho_num / rho_sat,
    }


def _shoot_qball_scaled(m_hat2: float, xi: float, r_hat_max: float = 45.0) -> dict[str, Any]:
    """Solve universal scaled 3D Q-ball ODE:
        f_hat'' + (2/r_hat) f_hat' = m_hat^2 f_hat - f_hat^3 + f_hat^5
    where r_hat = (M / sqrt(xi)) r, f_hat = sqrt(xi * lam4) / M * f, m_hat^2 = xi * (1 - omega_tilde^2) in (0, 3/16).
    """
    if not (0.0 < m_hat2 < 3.0 / 16.0):
        raise ValueError(f"m_hat2={m_hat2} outside (0, 3/16)")
    omega_tilde = math.sqrt(1.0 - m_hat2 / xi)

    def integrate_f0(f0_hat: float):
        def rhs(r, y):
            fv, dfv = y
            if r < 1e-8:
                ddf = (1.0 / 3.0) * (m_hat2 * fv - (fv ** 3) + (fv ** 5))
            else:
                ddf = -2.0 * dfv / r + m_hat2 * fv - (fv ** 3) + (fv ** 5)
            return [dfv, ddf]

        def ev_zero(r, y):
            return y[0]
        ev_zero.terminal = True
        ev_zero.direction = -1

        def ev_turn(r, y):
            return y[1] if r > 0.15 else -1.0
        ev_turn.terminal = True
        ev_turn.direction = 1

        sol = solve_ivp(
            rhs, (1e-6, r_hat_max), [f0_hat, 0.0],
            method="DOP853", events=[ev_zero, ev_turn], rtol=1e-9, atol=1e-11, max_step=0.5, dense_output=False,
        )
        if len(sol.t_events[0]) > 0:
            return +1.0, sol
        if len(sol.t_events[1]) > 0:
            return -1.0, sol
        return (1.0 if sol.y[0, -1] < 0 else -1.0), sol

    def integrate_dense(f0_hat: float):
        def rhs(r, y):
            fv, dfv = y
            if r < 1e-8:
                ddf = (1.0 / 3.0) * (m_hat2 * fv - (fv ** 3) + (fv ** 5))
            else:
                ddf = -2.0 * dfv / r + m_hat2 * fv - (fv ** 3) + (fv ** 5)
            return [dfv, ddf]

        def ev_zero(r, y):
            return y[0]
        ev_zero.terminal = True
        ev_zero.direction = -1

        def ev_turn(r, y):
            return y[1] if r > 0.15 else -1.0
        ev_turn.terminal = True
        ev_turn.direction = 1

        return solve_ivp(
            rhs, (1e-6, r_hat_max), [f0_hat, 0.0],
            method="DOP853", events=[ev_zero, ev_turn], rtol=1e-10, atol=1e-12, max_step=0.25, dense_output=True,
        )

    f2_min_energy = (0.25 - math.sqrt(max(0.0, 0.0625 - m_hat2 / 3.0))) / (1.0 / 3.0)
    f_lo = math.sqrt(f2_min_energy) * 1.0001
    f_peak = math.sqrt((1.0 + math.sqrt(max(0.0, 1.0 - 4.0 * m_hat2))) / 2.0)
    f_hi = f_peak * 0.9999999

    s_lo, _ = integrate_f0(f_lo)
    if s_lo > 0:
        f_lo *= 0.5
    s_hi, _ = integrate_f0(f_hi)
    if s_hi < 0:
        eps_hi = f_peak - f_lo
        eps_lo = 1e-13 * f_peak
        for _ in range(32):
            eps_mid = math.sqrt(eps_lo * eps_hi)
            s_m, _ = integrate_f0(f_peak - eps_mid)
            if s_m > 0:
                eps_lo = eps_mid
            else:
                eps_hi = eps_mid
        f0_hat_star = f_peak - math.sqrt(eps_lo * eps_hi)
    else:
        f0_hat_star = brentq(lambda f0: integrate_f0(f0)[0], f_lo, f_hi, xtol=1e-11, rtol=1e-11)
    sol = integrate_dense(f0_hat_star)

    r_hat = np.linspace(1e-6, float(sol.t[-1]), 2001)
    y_dense = sol.sol(r_hat)
    f_hat = y_dense[0]
    df_hat = y_dense[1]
    idx_min = int(np.argmin(np.abs(f_hat)))
    if idx_min < len(f_hat) - 1 and f_hat[idx_min] < 1e-3 * f0_hat_star:
        f_hat[idx_min:] = 0.0
        df_hat[idx_min:] = 0.0

    # Map back to tilde variables: r_tilde = sqrt(xi) * r_hat, f_tilde = f_hat / sqrt(xi)
    r_grid = math.sqrt(xi) * r_hat
    f_vals = f_hat / math.sqrt(xi)
    df_vals = df_hat / xi
    dr = r_grid[1] - r_grid[0]

    f2 = f_vals ** 2
    i2 = 4.0 * math.pi * float(np.trapezoid(f2 * (r_grid ** 2), r_grid))
    q_tilde = 2.0 * omega_tilde * i2
    t_grad = 4.0 * math.pi * float(np.trapezoid((df_vals ** 2) * (r_grid ** 2), r_grid))
    v_rel_vals = f2 - 0.5 * (f2 ** 2) + (xi / 3.0) * (f2 ** 3)
    u_pot = 4.0 * math.pi * float(np.trapezoid(v_rel_vals * (r_grid ** 2), r_grid))
    e_tilde = t_grad + (omega_tilde ** 2) * i2 + u_pot
    e_bind_tilde = q_tilde - e_tilde

    virial_res = abs(t_grad - 3.0 * ((omega_tilde ** 2) * i2 - u_pot)) / max(t_grad, 1e-15)
    cum_q = np.zeros_like(r_grid)
    integrand_q = 4.0 * math.pi * 2.0 * omega_tilde * f2 * (r_grid ** 2)
    cum_q[1:] = np.cumsum(0.5 * (integrand_q[:-1] + integrand_q[1:]) * dr)
    r90_tilde = float(np.interp(0.9 * q_tilde, cum_q, r_grid))

    return {
        "omega_tilde": float(omega_tilde),
        "f0_tilde": float(f0_hat_star / math.sqrt(xi)),
        "Q_tilde": float(q_tilde),
        "E_tilde": float(e_tilde),
        "E_bind_tilde": float(e_bind_tilde),
        "R90_tilde": float(r90_tilde),
        "T_grad": float(t_grad),
        "virial_residual": float(virial_res),
    }


def solve_qball_branch(xi: float = 10.0) -> dict[str, Any]:
    """Trace 3D relativistic Q-ball branch down to N_min, R_min and verify virial < 1e-3."""
    omega_sat = math.sqrt(1.0 - 3.0 / (16.0 * xi))
    # Scan m_hat^2 = xi*(1 - omega_tilde^2) across (0.008, 0.180), capturing both bulk branch & Q_min cusp
    m_hat2_vals = np.concatenate([
        np.linspace(0.160, 0.12, 5),
        np.geomspace(0.11, 0.008, 15),
    ])
    branch = []
    for mh2 in m_hat2_vals:
        r_hat_max = max(35.0, 3.0 / max(3.0 / 16.0 - float(mh2), 1e-3), 10.0 / math.sqrt(float(mh2)))
        try:
            res = _shoot_qball_scaled(float(mh2), xi=xi, r_hat_max=r_hat_max)
            if res["virial_residual"] < 1e-3 and res["Q_tilde"] > 0.0:
                branch.append(res)
        except Exception:
            continue

    assert len(branch) >= 10, f"Too few Q-ball solutions converged for xi={xi}: {len(branch)}"
    q_arr = np.array([b["Q_tilde"] for b in branch])
    e_bind_arr = np.array([b["E_bind_tilde"] for b in branch])
    idx_min = int(np.argmin(q_arr))
    min_pt = branch[idx_min]
    assert min_pt["virial_residual"] < 1e-3, f"Q-ball min-Q virial residual too large: {min_pt['virial_residual']}"

    # Absolute stability threshold E_bind > 0 (E < M Q)
    pos_bind = [b for b in branch if b["E_bind_tilde"] > 0.0]
    min_abs_stable = min(pos_bind, key=lambda b: b["Q_tilde"]) if pos_bind else None

    return {
        "xi": float(xi),
        "omega_sat_tilde": float(omega_sat),
        "branch": branch,
        "Q_tilde_min_cusp": min_pt,
        "Q_tilde_min_abs_stable": min_abs_stable,
    }


def solve_3d_gpp_droplet_nr(
    n_dimless: float,
    b_tilde: float = 0.25,
    gamma_g: float = 0.0,
    r_max: float = 20.0,
    n_grid: int = 500,
    r_init: float = 3.0,
    dtau: float = 0.015,
    max_steps: int = 12000,
) -> dict[str, Any]:
    """Solve 3D radial NR GPP ground state without or with gravity:
        -0.5 lap(chi) - |chi|^2 chi + b_tilde |chi|^4 chi + gamma_g Phi_G chi = mu chi.
    When b_tilde = 0.25 (saturation n_sat = 3.0), minimum particle number exists below which droplet evaporates.
    """
    r_grid = np.linspace(0.0, r_max, n_grid + 1)
    dr = r_grid[1] - r_grid[0]
    r_int = r_grid[1:-1]

    u = r_grid * np.exp(-0.5 * (r_grid / r_init) ** 2)
    u[-1] = 0.0
    u *= math.sqrt(n_dimless / (4.0 * math.pi * float(np.trapezoid(u * u, r_grid))))

    kin_diag = 1.0 / (dr ** 2)
    kin_off = -0.5 / (dr ** 2)

    def poisson(u_sq):
        m_enc = np.zeros_like(r_grid)
        m_enc[1:] = np.cumsum(0.5 * (u_sq[:-1] + u_sq[1:]) * dr)
        integ = np.zeros_like(r_grid)
        integ[1:] = u_sq[1:] / r_grid[1:]
        tail = np.zeros_like(r_grid)
        tail[:-1] = np.cumsum((0.5 * (integ[:-1] + integ[1:]) * dr)[::-1])[::-1]
        phi = np.zeros_like(r_grid)
        phi[1:] = -m_enc[1:] / r_grid[1:] - tail[1:]
        phi[0] = -tail[0]
        return phi

    def observables(u_vec):
        u_sq = u_vec ** 2
        n_chk = 4.0 * math.pi * float(np.trapezoid(u_sq, r_grid))
        du = np.diff(u_vec) / dr
        e_kin = 2.0 * math.pi * float(np.sum(du ** 2) * dr)
        n_dens = np.zeros_like(r_grid)
        n_dens[1:] = u_sq[1:] / (r_grid[1:] ** 2)
        chi0 = (4.0 * u_vec[1] - u_vec[2]) / (2.0 * dr)
        n_dens[0] = float(chi0 ** 2)
        phi_g = poisson(u_sq) if gamma_g != 0.0 else np.zeros_like(r_grid)
        e_grav = 0.5 * gamma_g * 4.0 * math.pi * float(np.trapezoid(u_sq * phi_g, r_grid))
        e_att = -0.5 * 4.0 * math.pi * float(np.trapezoid((n_dens ** 2) * (r_grid ** 2), r_grid))
        e_rep = (b_tilde / 3.0) * 4.0 * math.pi * float(np.trapezoid((n_dens ** 3) * (r_grid ** 2), r_grid))
        e_tot = e_kin + e_grav + e_att + e_rep
        mu = (e_kin + 2.0 * e_grav + 2.0 * e_att + 3.0 * e_rep) / n_chk
        virial_res = abs(2.0 * e_kin + e_grav + 3.0 * e_att + 6.0 * e_rep) / max(e_kin, 1e-12)
        cum_n = np.zeros_like(r_grid)
        cum_n[1:] = 4.0 * math.pi * np.cumsum(0.5 * (u_sq[:-1] + u_sq[1:]) * dr)
        r90 = float(np.interp(0.9 * n_chk, cum_n, r_grid))
        return {
            "N": float(n_chk),
            "E_tot": float(e_tot),
            "E_kin": float(e_kin),
            "E_att": float(e_att),
            "E_rep": float(e_rep),
            "E_grav": float(e_grav),
            "mu": float(mu),
            "virial_residual": float(virial_res),
            "n_center": float(n_dens[0]),
            "R_90": float(r90),
        }

    prev_e = None
    for step in range(max_steps):
        u_sq = u * u
        n_int = u_sq[1:-1] / (r_int ** 2)
        phi_g = poisson(u_sq) if gamma_g != 0.0 else np.zeros_like(r_grid)
        v_eff = -n_int + b_tilde * (n_int ** 2) + gamma_g * phi_g[1:-1]
        diag = 1.0 + dtau * (kin_diag + v_eff)
        off = np.full(len(r_int) - 1, dtau * kin_off)
        ab = np.zeros((3, len(diag)))
        ab[0, 1:] = off
        ab[1, :] = diag
        ab[2, :-1] = off
        u[1:-1] = solve_banded((1, 1), ab, u[1:-1])
        norm_sq = 4.0 * math.pi * float(np.trapezoid(u * u, r_grid))
        u *= math.sqrt(n_dimless / norm_sq)
        if step % 40 == 39:
            obs = observables(u)
            if obs["n_center"] < 1e-4:
                return {"converged": False, "evaporated": True, "r_grid": r_grid, "u": u, **obs}
            if prev_e is not None and abs(obs["E_tot"] - prev_e) < 1e-9 and obs["virial_residual"] < 5e-4:
                return {"converged": True, "evaporated": False, "r_grid": r_grid, "u": u, **obs}
            prev_e = obs["E_tot"]

    obs = observables(u)
    evap = obs["n_center"] < 1e-3 or obs["E_tot"] > 0.0
    return {"converged": (obs["virial_residual"] < 1e-3) and (not evap), "evaporated": evap, "r_grid": r_grid, "u": u, **obs}


def verify_3d_gpp_branch_and_convergence() -> dict[str, Any]:
    """Trace 3D NR GPP droplet branch (gamma_G=0, b_tilde=0.25) down to evaporation threshold + 2x grid check."""
    # In dimensionless GPP units (-|chi|^2 + 0.25 |chi|^4), n_sat = 3.0, mu_sat = -0.75.
    n_vals = [150.0, 100.0, 70.0, 50.0, 42.0, 35.0, 32.0]
    branch = []
    for nv in n_vals:
        sol = solve_3d_gpp_droplet_nr(nv, b_tilde=0.25, gamma_g=0.0, r_max=18.0, n_grid=450, r_init=1.8, dtau=0.012, max_steps=9000)
        if sol["converged"]:
            assert sol["virial_residual"] < 1e-3
            branch.append({k: sol[k] for k in ("N", "E_tot", "mu", "R_90", "n_center", "virial_residual")})

    # Grid refinement (n_grid=400 vs 800) at bound state N=70.0
    sol_c = solve_3d_gpp_droplet_nr(70.0, b_tilde=0.25, gamma_g=0.0, r_max=18.0, n_grid=400, r_init=1.8, dtau=0.012)
    sol_f = solve_3d_gpp_droplet_nr(70.0, b_tilde=0.25, gamma_g=0.0, r_max=18.0, n_grid=800, r_init=1.8, dtau=0.012)
    assert sol_c["converged"] and sol_f["converged"]
    r90_diff = abs(sol_f["R_90"] - sol_c["R_90"]) / sol_f["R_90"]
    etot_diff = abs(sol_f["E_tot"] - sol_c["E_tot"]) / abs(sol_f["E_tot"])
    assert r90_diff < 1e-3 and etot_diff < 1e-3

    # Locate absolute stability threshold N_min (where E_tot crosses 0) by bisection
    n_lo, n_hi = 35.0, 50.0
    for _ in range(12):
        n_mid = 0.5 * (n_lo + n_hi)
        res = solve_3d_gpp_droplet_nr(n_mid, b_tilde=0.25, gamma_g=0.0, r_max=18.0, n_grid=400, r_init=1.8, dtau=0.012, max_steps=8000)
        if res["converged"] and res["E_tot"] < 0.0:
            n_hi = n_mid
        else:
            n_lo = n_mid
    near_min = solve_3d_gpp_droplet_nr(1.02 * n_hi, b_tilde=0.25, gamma_g=0.0, r_max=18.0, n_grid=500, r_init=1.8, dtau=0.012, max_steps=9000)

    # Convert dimensionless GPP N_min to physical (N_min, R_min, M_min) for representative parameter sets
    # Conversion: in GPP units, -0.5/M * lap - 2*a*n + 3*b*n^2 -> rescaling with 2*a -> 1, b_tilde = 3b/(4 a^2) * ... wait:
    # Let chi = chi_* chi_tilde, r = L_* r_tilde, mu = mu_* mu_tilde.
    # hbar^2/(M L_*^2) = 2 a chi_*^2 = 1 / L_*^2 * (hbar^2/M), and 3 b chi_*^4 / (2 a chi_*^2) = b_tilde chi_tilde^4 / chi_tilde^2
    # => chi_*^2 = 3 b_tilde_ratio? Specifically, at saturation: n_sat_phys = 3*a / (6*b) = a / (2 b) corresponds to n_sat_tilde = 3/(4 b_tilde) = 3.0 (when b_tilde = 0.25).
    # Wait: let's match EXACT coefficients of -0.5 lap(chi_tilde) - |chi_tilde|^2 chi_tilde + b_tilde |chi_tilde|^4 chi_tilde:
    # Divide physical GP (-1/(2M) lap chi - 2 a |chi|^2 chi + 3 b |chi|^4 chi = mu chi) by mu_0 = 1/(M L_*^2):
    # (1) 2 a chi_*^2 = 1/(M L_*^2)
    # (2) 3 b chi_*^4 = b_tilde / (M L_*^2)
    # Dividing (2) by (1): (3b / (2a)) chi_*^2 = b_tilde => chi_*^2 = (2 a b_tilde) / (3 b).
    # Since n_sat_phys = a/(2 b), chi_*^2 = (4/3) b_tilde * n_sat_phys. (At b_tilde=0.25, chi_*^2 = n_sat_phys / 3, so n_sat_tilde = 3.0!)
    # And L_* = 1 / sqrt(2 M a chi_*^2) = 1 / sqrt((8/3) M a^2 b_tilde * n_sat_phys / a) = sqrt(3 / (8 M a b_tilde n_sat_phys)).
    # At b_tilde = 0.25: L_* = sqrt(3 / (2 M a n_sat_phys))!
    # Therefore N_phys = chi_*^2 * L_*^3 * N_tilde = (n_sat_phys / 3) * (3 / (2 M a n_sat_phys))^(3/2) * N_tilde!
    return {
        "dimless_gpp_branch": branch,
        "N_min_dimless_b0p25": float(n_hi),
        "near_min_sol": {k: near_min[k] for k in ("N", "E_tot", "mu", "R_90", "n_center", "virial_residual")},
        "grid_refinement_N35": {
            "R_90_rel_diff": float(r90_diff),
            "E_tot_rel_diff": float(etot_diff),
        },
    }


def physical_droplet_minima_and_phases(rep_sets: list[dict[str, Any]], gpp_res: dict[str, Any]) -> list[dict[str, Any]]:
    """Map 3D droplet minima (R_min, N_min, M_min) and phase/finite-T scales to SI for each representative set."""
    n_min_dimless = gpp_res["N_min_dimless_b0p25"]
    r90_min_dimless = gpp_res["near_min_sol"]["R_90"]

    rows = []
    for item in rep_sets:
        pm = item["params"]
        sat = item["saturation"]
        p = mp.ModelAParams(
            mass_ev=pm["M_eV"],
            lam4_phys=pm["lam4_phys"],
            lambda_cutoff_ev=pm["Lambda_eV"],
            lam6=pm["lam6"],
            kappa=pm["kappa"],
        )
        # Check exact relativistic Q-ball for small-xi sets (e.g. Set D xi=0.5), and GPP scaling for NR sets
        a_tree = p.a_tree_ev_m2
        b_eff = p.b_eff_ev_m5
        if b_eff > 0.0 and p.xi >= 5.0:
            n_sat_nr = a_tree / (2.0 * b_eff)
            chi_star2_ev3 = n_sat_nr / 3.0
            l_star_ev_inv = math.sqrt(3.0 / (2.0 * p.mass_ev * a_tree * n_sat_nr))
            n_phys_min = chi_star2_ev3 * (l_star_ev_inv ** 3) * n_min_dimless
            r_min_m = r90_min_dimless * l_star_ev_inv * mp.HBARC_EV_M
            m_min_kg = n_phys_min * p.mass_ev * mp.EV_TO_KG
            method = "3D_NR_GPP_soliton_scaling"
        else:
            qb = solve_qball_branch(xi=p.xi)
            min_pt = qb["Q_tilde_min_abs_stable"] or qb["Q_tilde_min_cusp"]
            n_phys_min = min_pt["Q_tilde"] / p.lam4_phys
            r_min_m = (min_pt["R90_tilde"] / p.mass_ev) * mp.HBARC_EV_M
            m_min_kg = (min_pt["E_tilde"] * p.mass_ev / p.lam4_phys) * mp.EV_TO_KG
            method = "3D_Relativistic_QBall_ODE"

        rows.append({
            "name": item["name"],
            "method": method,
            "xi": sat["xi"],
            "N_min": float(n_phys_min),
            "R_min_m": float(r_min_m),
            "M_min_kg": float(m_min_kg),
            "delta_surf_10_90_m": sat["delta_surf_10_90_m"],
            "sigma_surf_J_m2": sat["sigma_surf_J_m2"],
            "R_grav_bulk_m": sat["R_grav_bulk_m"],
            "M_grav_bulk_kg": sat["M_grav_bulk_kg"],
            "R_GR_0p2_m": sat["R_GR_0p2_m"],
            "T_evap_K": sat["T_evap_K"],
            "T_bec_K": sat["T_bec_K"],
            "T_bec_over_T_evap": sat["T_bec_over_T_evap"],
            "quantum_depletion_frac": sat["quantum_depletion_frac"],
            "delta_LHY_core": sat["delta_LHY_core"],
            "cs_m_s": sat["cs_m_s"],
            "K_sat_Pa": sat["K_sat_Pa"],
        })
    return rows


def run_droplet_and_eos(rep_sets: list[dict[str, Any]]) -> dict[str, Any]:
    """Run all R1.2 EOS, 1D interface BVP, 3D Q-ball & GPP soliton, and phase/finite-T checks."""
    eos_checks = verify_eos_thermodynamic_identities()

    # 1D interface BVP across xi = 0.5 (relativistic), 10.0, 100.0 (NR) + 2x grid refinement at xi=10
    iface_xi0p5 = solve_1d_planar_interface(xi=0.5, n_mesh=400)
    iface_xi10_coarse = solve_1d_planar_interface(xi=10.0, n_mesh=400)
    iface_xi10_fine = solve_1d_planar_interface(xi=10.0, n_mesh=800)
    iface_xi100 = solve_1d_planar_interface(xi=100.0, n_mesh=400)
    iface_sigma_conv = abs(iface_xi10_fine["sigma_grand_integral"] - iface_xi10_coarse["sigma_grand_integral"]) / iface_xi10_fine["sigma_grand_integral"]
    assert iface_sigma_conv < 1e-6

    # 3D Q-ball branch at xi = 0.5 (Set D) and xi = 10.0
    qball_xi0p5 = solve_qball_branch(xi=0.5)
    qball_xi10 = solve_qball_branch(xi=10.0)

    # 3D NR GPP droplet branch & 2x grid convergence
    gpp_nr = verify_3d_gpp_branch_and_convergence()

    # Physical mapping of R_min, N_min, M_min, R_grav, phases, and finite-T bounds
    physical_minima = physical_droplet_minima_and_phases(rep_sets, gpp_nr)

    return {
        "eos_thermodynamic_checks": eos_checks,
        "interface_1d_xi0p5": {k: v for k, v in iface_xi0p5.items() if k not in ("x_eval", "rho_over_rho_sat")},
        "interface_1d_xi10": {k: v for k, v in iface_xi10_coarse.items() if k not in ("x_eval", "rho_over_rho_sat")},
        "interface_1d_xi100": {k: v for k, v in iface_xi100.items() if k not in ("x_eval", "rho_over_rho_sat")},
        "interface_1d_xi10_2x_sigma_rel_diff": float(iface_sigma_conv),
        "interface_profiles_for_plot": {
            "xi0p5_x_over_ell0": (iface_xi0p5["x_eval"] / iface_xi0p5["ell_0_analytic"]).tolist(),
            "xi0p5_rho_norm": iface_xi0p5["rho_over_rho_sat"].tolist(),
            "xi10_x_over_ell0": (iface_xi10_coarse["x_eval"] / iface_xi10_coarse["ell_0_analytic"]).tolist(),
            "xi10_rho_norm": iface_xi10_coarse["rho_over_rho_sat"].tolist(),
        },
        "qball_3d_xi0p5": qball_xi0p5,
        "qball_3d_xi10": qball_xi10,
        "gpp_3d_nr_branch": gpp_nr,
        "physical_droplet_minima_and_phases": physical_minima,
        "phase_summary": {
            "dilute_gas_spinodal": "0 < n < n_spinodal (cs^2 < 0): Jeans/spinodal clumping instability",
            "tensile_metastable_liquid": "n_spinodal < n < n_sat (P < 0, cs^2 > 0): metastable unless nucleated",
            "self_bound_superfluid_liquid": "n = n_sat (P = 0, cs^2 = 3/(16*xi) > 0): Goldstone phonon omega = cs*k at T=0",
            "compressed_stiff_fluid": "n > n_sat (P > 0, cs^2 -> 1/2 as rho -> inf): requires external containment",
            "finite_T_static_boundary": (
                "T_evap ~ e_bind/k_B and ideal BEC T_bec are static bounds; non-equilibrium droplet evaporation, "
                "viscous phonon thermalization, and finite-T QFT phase transitions require dedicated dynamical follow-up."
            ),
        },
    }
