"""Experiments 002, 004, 005, and 008: linear stability, 3D equilibria,
critical collapse mass, real-time perturbation stability, and ordinary-matter accumulation.

Dimensionless Gross-Pitaevskii-Poisson (GPP) units:
  hbar = M = 1, 4*pi*G = 1, a = 1/2 (so -2a|chi|^2 = -|chi|^2),
  b_tilde = 3*b, c_lhy >= 0, gamma_G in {0.0, 1.0}.
Energy functional:
  E = E_kin + E_grav + E_att + E_rep + E_lhy + E_ext
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import brentq


def bogoliubov_jeans_omega2(k_vals, n0, b_tilde=0.0, gamma_g=1.0):
    """Analytical Bogoliubov-Jeans squared frequency omega^2(k)."""
    k2 = np.asarray(k_vals, dtype=float) ** 2
    eff_cs2 = n0 * (-1.0 + 2.0 * b_tilde * n0)
    return 0.25 * (k2 ** 2) + eff_cs2 * k2 - gamma_g * n0


def run_exp002_linear_stability():
    """Run Experiment 002: vacuum & uniform-background linear stability."""
    k_grid = np.linspace(0.02, 3.0, 300)
    vacuum_omega2 = bogoliubov_jeans_omega2(k_grid, n0=0.0, b_tilde=0.2, gamma_g=1.0)
    assert np.all(vacuum_omega2 > 0.0)

    cases = [
        {"label": "A_low_density", "n0": 1.0, "b_tilde": 0.2, "gamma_g": 1.0},
        {"label": "A_above_spinodal", "n0": 3.0, "b_tilde": 0.2, "gamma_g": 1.0},
        {"label": "A_saturated", "n0": 3.75, "b_tilde": 0.2, "gamma_g": 1.0},
        {"label": "B_attractive", "n0": 1.0, "b_tilde": 0.0, "gamma_g": 0.0},
        {"label": "C_attractive_gravity", "n0": 1.0, "b_tilde": 0.0, "gamma_g": 1.0},
    ]

    summary = []
    curves = {"k": k_grid.tolist()}
    for cfg in cases:
        omega2 = bogoliubov_jeans_omega2(k_grid, cfg["n0"], cfg["b_tilde"], cfg["gamma_g"])
        growth = np.sqrt(np.maximum(0.0, -omega2))
        n0 = cfg["n0"]
        eff_stiff = n0 * (-1.0 + 2.0 * cfg["b_tilde"] * n0)
        # Solve 0.25 * k^4 + eff_stiff * k^2 - gamma_g * n0 = 0 for k_J^2.
        disc = eff_stiff ** 2 + cfg["gamma_g"] * n0
        k_j2 = 2.0 * (-eff_stiff + np.sqrt(disc))
        k_jeans = float(np.sqrt(max(0.0, k_j2)))
        k_max = float(np.sqrt(max(0.0, -2.0 * eff_stiff)))
        gamma_max = float(np.sqrt(max(0.0, eff_stiff ** 2 + cfg["gamma_g"] * n0))) if eff_stiff < 0 else float(np.sqrt(cfg["gamma_g"] * n0))
        summary.append({
            **cfg,
            "spinodal_density": (0.5 / cfg["b_tilde"]) if cfg["b_tilde"] > 0 else None,
            "saturation_density": (0.75 / cfg["b_tilde"]) if cfg["b_tilde"] > 0 else None,
            "k_jeans": k_jeans,
            "k_most_unstable": k_max,
            "max_growth_rate": gamma_max,
            "linearly_unstable": bool(gamma_max > 0.0),
        })
        curves[f"{cfg['label']}_omega2"] = omega2.tolist()
        curves[f"{cfg['label']}_growth"] = growth.tolist()

    return {"cases": summary, "curves": curves}


def gaussian_energy_components(radius, particle_num, b_tilde=0.0, gamma_g=1.0, c_lhy=0.0):
    """Exact Gaussian variational energy E(R) and virial terms."""
    r = np.asarray(radius, dtype=float)
    n = particle_num
    e_kin = 0.75 * n / (r ** 2)
    e_grav = -gamma_g * (n ** 2) / (4.0 * np.pi * np.sqrt(2.0 * np.pi) * r)
    e_att = -0.5 * (n ** 2) / (((2.0 * np.pi) ** 1.5) * (r ** 3))
    e_rep = (b_tilde / 3.0) * (n ** 3) / ((3.0 ** 1.5) * (np.pi ** 3) * (r ** 6))
    # int |chi|^5 d^3r for chi = sqrt(N)*(pi*R^2)^(-3/4)*exp(-r^2/(2R^2)):
    # = N^(5/2) * (pi*R^2)^(-15/4) * (2*pi/5)^(3/2) * R^3 * pi^(3/2) = N^(5/2) * (2/5)^(3/2) * pi^(-9/4) * R^(-9/2)
    e_lhy = (2.0 / 5.0) * c_lhy * (n ** 2.5) * ((0.4) ** 1.5) / ((np.pi ** 2.25) * (r ** 4.5))
    return e_kin + e_grav + e_att + e_rep + e_lhy


def solve_spherical_poisson(r_grid, u_sq):
    """Solve (1/r^2) d/dr(r^2 dPhi/dr) = u_sq/r^2 with Phi(inf)=0 via trapezoidal quadrature."""
    dr = r_grid[1] - r_grid[0]
    m_enc = np.zeros_like(r_grid)
    m_enc[1:] = np.cumsum(0.5 * (u_sq[:-1] + u_sq[1:]) * dr)

    integrand = np.zeros_like(r_grid)
    integrand[1:] = u_sq[1:] / r_grid[1:]
    tail = np.zeros_like(r_grid)
    tail[:-1] = np.cumsum((0.5 * (integrand[:-1] + integrand[1:]) * dr)[::-1])[::-1]

    phi = np.zeros_like(r_grid)
    phi[1:] = -m_enc[1:] / r_grid[1:] - tail[1:]
    phi[0] = -tail[0]
    return phi


def external_potential_profile(r_grid, alpha_ext, r_body=2.5):
    """Smooth C^1 spherical ordinary-matter gravitational potential."""
    if alpha_ext == 0.0:
        return np.zeros_like(r_grid), np.zeros_like(r_grid)
    phi = np.where(
        r_grid <= r_body,
        -alpha_ext * (3.0 - (r_grid / r_body) ** 2) / (2.0 * r_body),
        -alpha_ext / np.maximum(r_grid, 1e-12),
    )
    r_dphi = np.where(
        r_grid <= r_body,
        alpha_ext * (r_grid ** 2) / (r_body ** 3),
        alpha_ext / np.maximum(r_grid, 1e-12),
    )
    return phi, r_dphi


def compute_radial_observables(r_grid, u_vec, b_tilde=0.0, gamma_g=1.0, c_lhy=0.0, alpha_ext=0.0, r_body=2.5):
    """Compute particle number, energies, chemical potential, virial residual, and R_90."""
    dr = r_grid[1] - r_grid[0]
    u_abs2 = np.abs(u_vec) ** 2
    n_check = 4.0 * np.pi * float(np.trapezoid(u_abs2, r_grid))

    du = np.diff(u_vec) / dr
    e_kin = 2.0 * np.pi * float(np.sum(np.abs(du) ** 2) * dr)

    r_safe = r_grid[1:]
    n_dens = np.zeros_like(r_grid)
    n_dens[1:] = u_abs2[1:] / (r_safe ** 2)
    # Quadratic extrapolation at origin using chi(r) = u(r)/r:
    chi0 = (4.0 * u_vec[1] - u_vec[2]) / (2.0 * dr)
    n_dens[0] = float(np.abs(chi0) ** 2)

    phi_g = solve_spherical_poisson(r_grid, u_abs2) if gamma_g != 0.0 else np.zeros_like(r_grid)
    phi_ext, r_dphi_ext = external_potential_profile(r_grid, alpha_ext, r_body)

    e_grav = 0.5 * gamma_g * 4.0 * np.pi * float(np.trapezoid(u_abs2 * phi_g, r_grid))
    e_att = -0.5 * 4.0 * np.pi * float(np.trapezoid((n_dens ** 2) * (r_grid ** 2), r_grid))
    e_rep = (b_tilde / 3.0) * 4.0 * np.pi * float(np.trapezoid((n_dens ** 3) * (r_grid ** 2), r_grid))
    e_lhy = 0.4 * c_lhy * 4.0 * np.pi * float(np.trapezoid((n_dens ** 2.5) * (r_grid ** 2), r_grid))
    e_ext = 4.0 * np.pi * float(np.trapezoid(u_abs2 * phi_ext, r_grid))
    w_ext = -4.0 * np.pi * float(np.trapezoid(u_abs2 * r_dphi_ext, r_grid))

    e_tot = e_kin + e_grav + e_att + e_rep + e_lhy + e_ext
    mu = (e_kin + 2.0 * e_grav + 2.0 * e_att + 3.0 * e_rep + 2.5 * e_lhy + e_ext) / n_check
    virial_num = 2.0 * e_kin + e_grav + 3.0 * e_att + 6.0 * e_rep + 4.5 * e_lhy + w_ext
    virial_res = abs(virial_num) / max(e_kin, 1e-12)

    cum_n = np.zeros_like(r_grid)
    cum_n[1:] = 4.0 * np.pi * np.cumsum(0.5 * (u_abs2[:-1] + u_abs2[1:]) * dr)
    r90 = float(np.interp(0.9 * n_check, cum_n, r_grid))
    return {
        "N": n_check,
        "E_tot": e_tot,
        "E_kin": e_kin,
        "E_grav": e_grav,
        "E_att": e_att,
        "E_rep": e_rep,
        "E_lhy": e_lhy,
        "E_ext": e_ext,
        "mu": float(mu),
        "virial_residual": float(virial_res),
        "n_center": float(n_dens[0]),
        "R_90": r90,
    }


def _tridiagonal_solve_interior(diag, off_diag, rhs):
    """Solve symmetric/complex tridiagonal system via scipy.linalg.solve_banded."""
    ab = np.zeros((3, len(diag)), dtype=rhs.dtype)
    ab[0, 1:] = off_diag
    ab[1, :] = diag
    ab[2, :-1] = off_diag
    return solve_banded((1, 1), ab, rhs)


def solve_ground_state_imaginary_time(
    particle_num,
    b_tilde=0.0,
    gamma_g=1.0,
    c_lhy=0.0,
    alpha_ext=0.0,
    r_body=2.5,
    r_max=40.0,
    n_grid=500,
    r_init=4.0,
    dtau=0.03,
    max_steps=6000,
    tol=1e-9,
):
    """Find stable radial ground state u(r)=r*chi(r) via backward-Euler imaginary time."""
    r_grid = np.linspace(0.0, r_max, n_grid + 1)
    dr = r_grid[1] - r_grid[0]
    r_int = r_grid[1:-1]

    chi = np.exp(-0.5 * (r_grid / r_init) ** 2)
    u = r_grid * chi
    u[-1] = 0.0
    norm = np.sqrt(particle_num / (4.0 * np.pi * np.trapezoid(u * u, r_grid)))
    u *= norm

    phi_ext, _ = external_potential_profile(r_grid, alpha_ext, r_body)
    kin_diag = 1.0 / (dr ** 2)
    kin_off = -0.5 / (dr ** 2)

    prev_e = None
    collapsed = False
    density_cap = 80.0 if (b_tilde == 0.0 and c_lhy == 0.0) else 5e4
    for step in range(max_steps):
        u_sq = u * u
        n_int = u_sq[1:-1] / (r_int ** 2)
        if np.max(n_int) > density_cap or not np.all(np.isfinite(n_int)):
            collapsed = True
            break
        phi_g = solve_spherical_poisson(r_grid, u_sq) if gamma_g != 0.0 else np.zeros_like(r_grid)
        v_eff = (
            -n_int
            + b_tilde * (n_int ** 2)
            + c_lhy * (n_int ** 1.5)
            + gamma_g * phi_g[1:-1]
            + phi_ext[1:-1]
        )
        diag = 1.0 + dtau * (kin_diag + v_eff)
        off = np.full(len(r_int) - 1, dtau * kin_off)
        u_new_int = _tridiagonal_solve_interior(diag, off, u[1:-1])
        u[1:-1] = u_new_int
        norm_sq = 4.0 * np.pi * float(np.trapezoid(u * u, r_grid))
        if norm_sq <= 0.0 or not np.isfinite(norm_sq):
            collapsed = True
            break
        u *= np.sqrt(particle_num / norm_sq)

        if step % 25 == 24:
            obs = compute_radial_observables(r_grid, u, b_tilde, gamma_g, c_lhy, alpha_ext, r_body)
            if prev_e is not None and abs(obs["E_tot"] - prev_e) < tol and obs["virial_residual"] < 5e-4:
                return {"converged": True, "collapsed": False, "r_grid": r_grid, "u": u, **obs}
            prev_e = obs["E_tot"]

    if collapsed:
        return {"converged": False, "collapsed": True}
    obs = compute_radial_observables(r_grid, u, b_tilde, gamma_g, c_lhy, alpha_ext, r_body)
    return {"converged": obs["virial_residual"] < 2e-3, "collapsed": False, "r_grid": r_grid, "u": u, **obs}


def shoot_radial_stationary(chi0, mu, b_tilde=0.0, gamma_g=1.0, r_end=28.0):
    """Shoot 3D stationary radial GPP ODE from r=0 outward to check turning points and Townes."""
    def rhs(r, y):
        chi, dchi, phi, dphi = y
        if r < 1e-8:
            ddchi = (2.0 / 3.0) * (-chi ** 3 + b_tilde * (chi ** 5) + (gamma_g * phi - mu) * chi)
            ddphi = (1.0 / 3.0) * (chi ** 2)
        else:
            ddchi = -2.0 * dchi / r + 2.0 * (-chi ** 3 + b_tilde * (chi ** 5) + (gamma_g * phi - mu) * chi)
            ddphi = -2.0 * dphi / r + chi ** 2
        return [dchi, ddchi, dphi, ddphi]

    def hit_zero(r, y):
        return y[0]
    hit_zero.terminal = True
    hit_zero.direction = -1

    sol = solve_ivp(rhs, (1e-6, r_end), [chi0, 0.0, 0.0, 0.0], events=hit_zero, rtol=1e-10, atol=1e-12, max_step=0.05)
    has_node = len(sol.t_events[0]) > 0
    return sol, has_node


def solve_townes_soliton():
    """Solve exact 3D Model B Townes soliton (-0.5 lap chi - chi^3 = -chi) by shooting."""
    def shoot(chi0):
        sol, has_node = shoot_radial_stationary(chi0, mu=-1.0, b_tilde=0.0, gamma_g=0.0, r_end=16.0)
        if has_node:
            return -1.0
        return float(sol.y[0, -1])

    chi0_star = brentq(shoot, 4.0, 4.5, xtol=1e-12)
    sol, _ = shoot_radial_stationary(chi0_star, mu=-1.0, b_tilde=0.0, gamma_g=0.0, r_end=16.0)
    r_vals = np.linspace(0.0, 14.0, 2801)
    chi_vals = np.interp(r_vals, sol.t, sol.y[0])
    # Trim exponential tail instability beyond numerical minimum.
    min_idx = int(np.argmin(np.abs(chi_vals)))
    chi_vals[min_idx:] = 0.0
    u_vals = r_vals * chi_vals
    obs = compute_radial_observables(r_vals, u_vals, b_tilde=0.0, gamma_g=0.0)
    assert obs["virial_residual"] < 5e-4, f"Townes virial failed: {obs['virial_residual']}"
    # Re-sample onto dt-friendly dr=0.02 grid for real-time Crank-Nicolson test
    r_rt = np.linspace(0.0, 14.0, 701)
    u_rt = r_rt * np.interp(r_rt, r_vals, chi_vals)
    return {"chi0": float(chi0_star), "r_grid": r_rt, "u": u_rt, **obs}


def run_realtime_perturbation(r_grid, u_eq, stretch=0.98, b_tilde=0.0, gamma_g=1.0, c_lhy=0.0, dt=0.01, t_end=30.0):
    """Evolve perturbed equilibrium under unitary 3D radial Crank-Nicolson."""
    dr = r_grid[1] - r_grid[0]
    r_int = r_grid[1:-1]
    u_pert = np.interp(r_grid / stretch, r_grid, u_eq, left=0.0, right=0.0) / (stretch ** 1.5)
    norm0 = 4.0 * np.pi * float(np.trapezoid(np.abs(u_eq) ** 2, r_grid))
    norm_p = 4.0 * np.pi * float(np.trapezoid(np.abs(u_pert) ** 2, r_grid))
    u = u_pert.astype(np.complex128) * np.sqrt(norm0 / norm_p)

    kin_diag = 1.0 / (dr ** 2)
    kin_off = -0.5 / (dr ** 2)
    n_steps = int(round(t_end / dt))
    times = []
    n_centers = []
    energies = []
    collapsed = False

    def potential_int(u_vec):
        u_sq = np.abs(u_vec) ** 2
        n_int = u_sq[1:-1] / (r_int ** 2)
        phi_g = solve_spherical_poisson(r_grid, u_sq) if gamma_g != 0.0 else np.zeros_like(r_grid)
        return -n_int + b_tilde * (n_int ** 2) + c_lhy * (n_int ** 1.5) + gamma_g * phi_g[1:-1]

    v_curr = potential_int(u)
    for step in range(n_steps + 1):
        if step % 20 == 0:
            obs = compute_radial_observables(r_grid, u, b_tilde, gamma_g, c_lhy)
            times.append(step * dt)
            n_centers.append(obs["n_center"])
            energies.append(obs["E_tot"])
            if obs["n_center"] > 50.0 * max(n_centers[0], 1.0):
                collapsed = True
                break
        if step == n_steps:
            break

        # Predictor-corrector Crank-Nicolson step for unitary norm & energy conservation.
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
            u_next[1:-1] = _tridiagonal_solve_interior(diag, off, rhs)
            v_pred = potential_int(u_next)
        u = u_next
        v_curr = v_pred

    norm_final = 4.0 * np.pi * float(np.trapezoid(np.abs(u) ** 2, r_grid))
    norm_drift = abs(norm_final - norm0) / norm0
    e_drift = abs(energies[-1] - energies[0]) / max(abs(energies[0]), 1e-12)
    return {
        "collapsed": collapsed,
        "norm_drift": float(norm_drift),
        "energy_drift": float(e_drift),
        "times": times,
        "n_center_over_initial": [float(v / max(n_centers[0], 1e-12)) for v in n_centers],
    }


def _find_model_c_critical_mass(alpha_ext=0.0, r_body=2.5):
    """Bisect critical collapse particle number N_max for Model C."""
    n_lo = 5.0 if alpha_ext == 0.0 else 1.5
    n_hi = 18.0
    while True:
        res_hi = solve_ground_state_imaginary_time(
            n_hi, b_tilde=0.0, gamma_g=1.0, alpha_ext=alpha_ext, r_body=r_body,
            r_max=36.0, n_grid=500, r_init=3.0, dtau=0.02, max_steps=5000
        )
        if res_hi["collapsed"] or not res_hi["converged"]:
            break
        n_hi *= 1.3
    for _ in range(15):
        n_mid = 0.5 * (n_lo + n_hi)
        res = solve_ground_state_imaginary_time(
            n_mid, b_tilde=0.0, gamma_g=1.0, alpha_ext=alpha_ext, r_body=r_body,
            r_max=36.0, n_grid=500, r_init=3.2, dtau=0.02, max_steps=7000
        )
        if res["converged"] and not res["collapsed"]:
            n_lo = n_mid
        else:
            n_hi = n_mid
    best = solve_ground_state_imaginary_time(
        0.99 * n_lo, b_tilde=0.0, gamma_g=1.0, alpha_ext=alpha_ext, r_body=r_body,
        r_max=36.0, n_grid=500, r_init=3.2, dtau=0.02, max_steps=9000
    )
    return float(n_lo), best


def run_exp004_005_equilibria():
    """Run Experiments 004 & 005: equilibria, critical mass, and real-time stability."""
    # 1. Verify Poisson solver against analytical Gaussian gravitational energy.
    r_test = np.linspace(0.0, 30.0, 601)
    u_test = r_test * np.sqrt(10.0) * (np.pi * 9.0) ** (-0.75) * np.exp(-0.5 * (r_test / 3.0) ** 2)
    obs_test = compute_radial_observables(r_test, u_test, b_tilde=0.0, gamma_g=1.0)
    e_grav_exact = -(10.0 ** 2) / (4.0 * np.pi * np.sqrt(2.0 * np.pi) * 3.0)
    assert abs(obs_test["E_grav"] - e_grav_exact) / abs(e_grav_exact) < 5e-4

    # 2. Analytical Gaussian Model C threshold: N_max_gauss = sqrt(6 * pi^3), R_min = sqrt(3)
    n_max_gauss_c = float(np.sqrt(6.0 * (np.pi ** 3)))
    r_min_gauss_c = float(np.sqrt(3.0))

    # 3. Exact PDE Model C branch and critical mass
    n_max_c, c_near_crit = _find_model_c_critical_mass(alpha_ext=0.0)
    assert c_near_crit["virial_residual"] < 1e-3

    c_branch = []
    for frac in (0.25, 0.45, 0.65, 0.80, 0.92, 0.98):
        n_val = frac * n_max_c
        r_max = 95.0 if frac < 0.35 else (65.0 if frac < 0.6 else 40.0)
        r_init = 18.0 if frac < 0.35 else (10.0 if frac < 0.6 else 4.0)
        dtau = 0.25 if frac < 0.35 else (0.10 if frac < 0.6 else 0.025)
        sol = solve_ground_state_imaginary_time(
            n_val, b_tilde=0.0, gamma_g=1.0, r_max=r_max, n_grid=550, r_init=r_init, dtau=dtau, max_steps=12000
        )
        assert sol["converged"] and sol["virial_residual"] < 1e-3
        c_branch.append({k: sol[k] for k in ("N", "E_tot", "mu", "R_90", "n_center", "virial_residual")})

    # 4. Exact PDE Model A branches (dilute -> saturated flat-top)
    a_branch = []
    for n_val in (12.0, 24.0, 36.0, 60.0, 100.0):
        r_max_a = 36.0 if n_val < 15.0 else 16.0
        n_grid_a = 600 if n_val < 15.0 else 800
        r_init_a = 4.5 if n_val < 15.0 else 2.0
        dtau_a = 0.025 if n_val < 15.0 else 0.01
        sol = solve_ground_state_imaginary_time(
            n_val, b_tilde=0.2, gamma_g=1.0, r_max=r_max_a, n_grid=n_grid_a, r_init=r_init_a, dtau=dtau_a, max_steps=10000
        )
        assert sol["converged"] and sol["virial_residual"] < 1e-3
        a_branch.append({k: sol[k] for k in ("N", "E_tot", "mu", "R_90", "n_center", "virial_residual")})

    # 5. Emergent Model D (LHY-stabilized C: b_tilde=0, c_lhy=0.4)
    d_branch = []
    for n_val in (15.0, 30.0, 45.0, 75.0):
        sol = solve_ground_state_imaginary_time(
            n_val, b_tilde=0.0, gamma_g=1.0, c_lhy=0.4, r_max=16.0, n_grid=800, r_init=2.0, dtau=0.01, max_steps=10000
        )
        assert sol["converged"] and sol["virial_residual"] < 1e-3
        d_branch.append({k: sol[k] for k in ("N", "E_tot", "mu", "R_90", "n_center", "virial_residual")})

    # 6. Model B exact 3D Townes soliton (positive total energy & unstable)
    townes = solve_townes_soliton()
    assert townes["E_tot"] > 0.0

    # 7. Real-time unitary stability tests (2% radial compression)
    c_sub = solve_ground_state_imaginary_time(
        0.70 * n_max_c, b_tilde=0.0, gamma_g=1.0, r_max=40.0, n_grid=500, r_init=6.0, dtau=0.05, max_steps=10000
    )
    a_super = solve_ground_state_imaginary_time(
        2.0 * n_max_c, b_tilde=0.2, gamma_g=1.0, r_max=16.0, n_grid=600, r_init=2.0, dtau=0.01, max_steps=10000
    )
    rt_townes = run_realtime_perturbation(townes["r_grid"], townes["u"], stretch=0.98, b_tilde=0.0, gamma_g=0.0, dt=0.004, t_end=8.0)
    rt_c_sub = run_realtime_perturbation(c_sub["r_grid"], c_sub["u"], stretch=0.98, b_tilde=0.0, gamma_g=1.0, dt=0.01, t_end=25.0)
    rt_a_super = run_realtime_perturbation(a_super["r_grid"], a_super["u"], stretch=0.98, b_tilde=0.2, gamma_g=1.0, dt=0.006, t_end=25.0)
    assert rt_townes["collapsed"]
    assert not rt_c_sub["collapsed"]
    assert not rt_a_super["collapsed"]
    assert rt_c_sub["norm_drift"] < 1e-4 and rt_a_super["norm_drift"] < 1e-4

    # 8. Gaussian E(R) curves for plotting
    r_curve = np.linspace(0.6, 8.0, 200)
    e_curve_a = gaussian_energy_components(r_curve, 20.0, b_tilde=0.2, gamma_g=1.0).tolist()
    e_curve_b = gaussian_energy_components(r_curve, 20.0, b_tilde=0.0, gamma_g=0.0).tolist()
    e_curve_c_sub = gaussian_energy_components(r_curve, 0.7 * n_max_gauss_c, b_tilde=0.0, gamma_g=1.0).tolist()
    e_curve_c_sup = gaussian_energy_components(r_curve, 1.15 * n_max_gauss_c, b_tilde=0.0, gamma_g=1.0).tolist()
    e_curve_d = gaussian_energy_components(r_curve, 20.0, b_tilde=0.0, gamma_g=1.0, c_lhy=0.4).tolist()

    # 9. Physical SI mapping for dimensionless Model C critical scale:
    # Length unit L_* = sqrt(a_phys / (4*pi*G*M^2)), Mass unit M_* = N * (hbar^2 / (M^2 * sqrt(a_phys * 4*pi*G))) * ...
    # Using exact dimensional analysis: L_* = sqrt(a_si / (4*pi*G*M_si^2))? Wait: in natural/SI:
    # E_kin ~ hbar^2/(M L^2), E_att ~ a_si N / L^3, E_grav ~ G M^2 N / L.
    # Balancing E_kin ~ E_grav and E_kin ~ E_att at N ~ N_max:
    # L_* = hbar / sqrt(2 * a_si * M_si^2 * ...); exact formula:
    # Let u_int = -a_si n^2, Phi_G = -G M / r (4*pi*G -> G_dim).
    # Rescaling x = L_* x_tilde, t = T_* t_tilde, chi = chi_* chi_tilde:
    # hbar^2/(M L_*^2) = 2 a_si chi_*^2 = 4*pi*G*M^2*chi_*^2 * L_*^2 => L_* = sqrt(a_si / (2*pi*G*M_si^2)),
    # chi_*^2 = hbar^2 / (2*M_si*a_si*L_*^2), N_phys = chi_*^2 * L_*^3 * N_tilde = hbar^2 * L_* / (2 * M_si * a_si) * N_tilde.
    hbar_si = 1.054571817e-34
    g_newton = 6.67430e-11
    c_si = 299792458.0
    ev_to_kg = 1.78266192e-36
    ev_m3_to_si = 1.602176634e-19 * (1.973269804e-7 ** 3)  # natural eV^-2 -> J*m^3
    physical_benchmarks = []
    for m_ev, a_nat_eVm2 in [(1e-5, 1e-26), (1e-3, 1e-24)]:
        m_kg = m_ev * ev_to_kg
        a_si = a_nat_eVm2 * ev_m3_to_si
        l_star = np.sqrt(a_si / (2.0 * np.pi * g_newton * (m_kg ** 2)))
        n_phys_factor = (hbar_si ** 2) * l_star / (2.0 * m_kg * a_si)
        m_crit_kg = n_max_c * n_phys_factor * m_kg
        r_crit_m = c_near_crit["R_90"] * l_star
        compactness = 2.0 * g_newton * m_crit_kg / (r_crit_m * (c_si ** 2))
        physical_benchmarks.append({
            "M_eV": m_ev,
            "a_natural_eV_m2": a_nat_eVm2,
            "L_star_m": float(l_star),
            "R_90_crit_m": float(r_crit_m),
            "M_crit_kg": float(m_crit_kg),
            "E_rest_crit_J": float(m_crit_kg * (c_si ** 2)),
            "GR_compactness_2GM_over_Rc2": float(compactness),
        })

    return {
        "model_C_critical": {
            "N_max_gaussian": n_max_gauss_c,
            "R_min_gaussian": r_min_gauss_c,
            "N_max_PDE": n_max_c,
            "R_90_min_PDE": float(c_near_crit["R_90"]),
            "n_center_max_PDE": float(c_near_crit["n_center"]),
            "virial_residual": float(c_near_crit["virial_residual"]),
        },
        "model_B_townes": {
            "N_townes": float(townes["N"]),
            "E_tot": float(townes["E_tot"]),
            "chi0": float(townes["chi0"]),
            "virial_residual": float(townes["virial_residual"]),
        },
        "model_A_saturation_density": 0.75 / 0.2,
        "model_D_saturation_density": float((5.0 / (6.0 * 0.4)) ** 2),
        "model_C_branch": c_branch,
        "model_A_branch": a_branch,
        "model_D_LHY_branch": d_branch,
        "realtime_perturbation": {
            "model_B_townes": rt_townes,
            "model_C_subcritical": rt_c_sub,
            "model_A_supercritical": rt_a_super,
        },
        "physical_benchmarks": physical_benchmarks,
        "gaussian_landscape": {
            "R": r_curve.tolist(),
            "E_A_N40": e_curve_a,
            "E_B_N20": e_curve_b,
            "E_C_sub": e_curve_c_sub,
            "E_C_sup": e_curve_c_sup,
            "E_D_N40": e_curve_d,
        },
    }


def run_exp008_ordinary_matter_accumulation(n_max_c_vacuum):
    """Run Experiment 008: accumulation around an ordinary-matter body."""
    alpha_values = [0.0, 0.2, 0.5, 1.0, 1.5]
    r_body = 2.5
    model_a_rows = []
    model_c_rows = []

    for alpha_ext in alpha_values:
        sol_a = solve_ground_state_imaginary_time(
            24.0, b_tilde=0.2, gamma_g=1.0, alpha_ext=alpha_ext, r_body=r_body,
            r_max=16.0, n_grid=800, r_init=2.0, dtau=0.01, max_steps=10000
        )
        assert sol_a["converged"] and sol_a["virial_residual"] < 1e-3
        model_a_rows.append({
            "alpha_ext": alpha_ext,
            "n_center": float(sol_a["n_center"]),
            "R_90": float(sol_a["R_90"]),
            "E_tot": float(sol_a["E_tot"]),
            "E_ext": float(sol_a["E_ext"]),
            "virial_residual": float(sol_a["virial_residual"]),
        })

        if alpha_ext == 0.0:
            n_crit = n_max_c_vacuum
        else:
            n_crit, _ = _find_model_c_critical_mass(alpha_ext=alpha_ext, r_body=r_body)
        model_c_rows.append({
            "alpha_ext": alpha_ext,
            "N_max_C": float(n_crit),
            "relative_to_vacuum": float(n_crit / n_max_c_vacuum),
        })

    assert model_c_rows[-1]["N_max_C"] < model_c_rows[0]["N_max_C"]
    return {
        "body_radius_dimless": r_body,
        "model_A_N24": model_a_rows,
        "model_C_critical_suppression": model_c_rows,
        "model_B_gravitational_accumulation": 0.0,
    }
