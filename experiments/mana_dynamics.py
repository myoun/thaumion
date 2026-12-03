"""Experiments 003, 006, and 007: 2D clumping, mana-to-phi conversion,
annihilation/decay lifetimes, and Model C WKB tunneling.
"""

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

import mana_equilibria as eq


def _evolve_2d_gpp(n0, b_tilde, gamma_g, length, n_pts, dt, t_end, pert_rms=0.03, single_kx=None):
    """2D periodic split-step Fourier solver for GPP models A, B, C."""
    dx = length / n_pts
    coords = np.linspace(0.0, length, n_pts, endpoint=False)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    k1 = 2.0 * np.pi * np.fft.fftfreq(n_pts, d=dx)
    kx, ky = np.meshgrid(k1, k1, indexing="ij")
    k2 = kx ** 2 + ky ** 2
    kin_phase = np.exp(-0.5j * k2 * dt)

    if single_kx is not None:
        chi = np.sqrt(n0) * (1.0 + pert_rms * np.cos(single_kx * xx)) + 0.0j
    else:
        rng = np.random.default_rng(20261203)
        noise = rng.normal(0.0, 1.0, (n_pts, n_pts)) + 1j * rng.normal(0.0, 1.0, (n_pts, n_pts))
        noise -= np.mean(noise)
        noise *= pert_rms / np.sqrt(np.mean(np.abs(noise) ** 2))
        chi = np.sqrt(n0) * (1.0 + noise)

    def potential_and_energy(psi):
        dens = np.abs(psi) ** 2
        dens_k = np.fft.fft2(dens)
        phi_k = np.zeros_like(dens_k)
        if gamma_g != 0.0:
            nonzero = k2 > 0.0
            # Jeans-swindle periodic Poisson: nabla^2 Phi_G = n - n0
            phi_k[nonzero] = -gamma_g * dens_k[nonzero] / k2[nonzero]
        phi_g = np.fft.ifft2(phi_k).real
        psi_k = np.fft.fft2(psi)
        e_kin = 0.5 * float(np.sum(k2 * (np.abs(psi_k) ** 2)).real) * (dx ** 2) / (n_pts ** 2)
        e_grav = 0.5 * float(np.sum(dens * phi_g)) * (dx ** 2)
        e_att = -0.5 * float(np.sum(dens ** 2)) * (dx ** 2)
        e_rep = (b_tilde / 3.0) * float(np.sum(dens ** 3)) * (dx ** 2)
        v_eff = -dens + b_tilde * (dens ** 2) + phi_g
        return v_eff, e_kin + e_grav + e_att + e_rep, float(np.max(dens)), float(np.std(dens) / np.mean(dens)), dens

    n_steps = int(round(t_end / dt))
    n_init = float(np.sum(np.abs(chi) ** 2)) * (dx ** 2)
    v_curr, e0, nmax0, c0, dens0 = potential_and_energy(chi)

    times = [0.0]
    n_max_hist = [nmax0]
    contrast_hist = [c0]
    mode_hist = [float(np.abs(np.fft.fft2(dens0)[1 if single_kx is None else int(round(single_kx * length / (2.0 * np.pi))), 0]))]
    blowup = False
    e_last = e0
    dens_final = dens0

    for step in range(1, n_steps + 1):
        chi = chi * np.exp(-0.5j * dt * v_curr)
        chi = np.fft.ifft2(kin_phase * np.fft.fft2(chi))
        v_curr, e_curr, nmax, contrast, dens = potential_and_energy(chi)
        chi = chi * np.exp(-0.5j * dt * v_curr)
        v_curr, e_curr, nmax, contrast, dens = potential_and_energy(chi)

        if step % 10 == 0 or step == n_steps:
            times.append(step * dt)
            n_max_hist.append(nmax)
            contrast_hist.append(contrast)
            e_last = e_curr
            dens_final = dens
            if single_kx is not None:
                m_idx = int(round(single_kx * length / (2.0 * np.pi)))
                mode_hist.append(float(np.abs(np.fft.fft2(dens)[m_idx, 0])))
            if nmax > 40.0 * max(n0, 0.05):
                blowup = True
                break

    n_final = float(np.sum(np.abs(chi) ** 2)) * (dx ** 2)
    return {
        "times": times,
        "n_max": n_max_hist,
        "contrast": contrast_hist,
        "mode_amp": mode_hist,
        "blowup": blowup,
        "norm_drift": float(abs(n_final - n_init) / n_init),
        "energy_drift": float(abs(e_last - e0) / max(abs(e0), 1e-12)),
        "final_density": dens_final,
    }


def run_exp003_natural_clumping():
    """Run Experiment 003: 2D clumping from random noise and linear growth verification."""
    length = 24.0
    n_pts = 64

    # 1. Verify linear growth rate against analytical Bogoliubov-Jeans prediction.
    k_mode = 2.0 * np.pi * 3.0 / length
    lin_run = _evolve_2d_gpp(
        n0=1.0, b_tilde=0.25, gamma_g=1.0, length=length, n_pts=n_pts,
        dt=0.01, t_end=3.0, pert_rms=1e-4, single_kx=k_mode
    )
    omega2_ana = float(eq.bogoliubov_jeans_omega2(k_mode, n0=1.0, b_tilde=0.25, gamma_g=1.0))
    gamma_ana = float(np.sqrt(-omega2_ana))
    t_arr = np.array(lin_run["times"])
    amp_arr = np.array(lin_run["mode_amp"])
    mask = (t_arr >= 1.5) & (t_arr <= 2.8)
    # Initial cos(kx) perturbation mixes growing & decaying branches: A*cosh(gamma*t) -> ~0.5*A*exp(gamma*t).
    slope = float(np.polyfit(t_arr[mask], np.log(amp_arr[mask]), 1)[0])
    growth_rel_err = abs(slope - gamma_ana) / gamma_ana
    assert growth_rel_err < 0.03, f"2D linear growth mismatch: {slope} vs {gamma_ana}"

    # 2. Run candidate models A, B, C (sub-critical & super-critical)
    run_a = _evolve_2d_gpp(n0=1.0, b_tilde=0.25, gamma_g=1.0, length=length, n_pts=n_pts, dt=0.0025, t_end=18.0)
    conv_coarse = _evolve_2d_gpp(n0=1.0, b_tilde=0.25, gamma_g=1.0, length=length, n_pts=n_pts, dt=0.008, t_end=7.0)
    conv_fine = _evolve_2d_gpp(n0=1.0, b_tilde=0.25, gamma_g=1.0, length=length, n_pts=n_pts, dt=0.004, t_end=7.0)
    dt_conv_diff = abs(conv_coarse["contrast"][-1] - conv_fine["contrast"][-1]) / conv_fine["contrast"][-1]
    assert dt_conv_diff < 1e-2, f"Model A timestep convergence diff too large: {dt_conv_diff}"
    assert conv_fine["energy_drift"] < 0.4 * conv_coarse["energy_drift"]
    assert not run_a["blowup"] and run_a["energy_drift"] < 1e-3 and run_a["norm_drift"] < 1e-10

    run_b = _evolve_2d_gpp(n0=1.0, b_tilde=0.0, gamma_g=0.0, length=length, n_pts=n_pts, dt=0.01, t_end=12.0)
    assert run_b["blowup"]

    run_c_sup = _evolve_2d_gpp(n0=1.0, b_tilde=0.0, gamma_g=1.0, length=length, n_pts=n_pts, dt=0.01, t_end=12.0)
    assert run_c_sup["blowup"]

    # Sub-critical total mass in 2D: n0 = 0.015 => N_2D = 8.64 < N_Townes_2D (~11.7)
    run_c_sub = _evolve_2d_gpp(n0=0.015, b_tilde=0.0, gamma_g=1.0, length=length, n_pts=n_pts, dt=0.02, t_end=45.0)
    assert not run_c_sub["blowup"] and run_c_sub["energy_drift"] < 1e-3

    return {
        "linear_growth_check": {
            "k_mode": float(k_mode),
            "gamma_analytic": gamma_ana,
            "gamma_2d_measured": slope,
            "relative_error": float(growth_rel_err),
        },
        "model_A_dt_convergence_rel_diff": float(dt_conv_diff),
        "cases": {
            "model_A": {k: run_a[k] for k in ("times", "n_max", "contrast", "blowup", "norm_drift", "energy_drift")},
            "model_B": {k: run_b[k] for k in ("times", "n_max", "contrast", "blowup", "norm_drift", "energy_drift")},
            "model_C_supercritical": {k: run_c_sup[k] for k in ("times", "n_max", "contrast", "blowup", "norm_drift", "energy_drift")},
            "model_C_subcritical": {k: run_c_sub[k] for k in ("times", "n_max", "contrast", "blowup", "norm_drift", "energy_drift")},
        },
        "snapshots": {
            "model_A_final": run_a["final_density"].tolist(),
            "model_B_collapse": run_b["final_density"].tolist(),
            "model_C_sub_final": run_c_sub["final_density"].tolist(),
            "model_C_sup_collapse": run_c_sup["final_density"].tolist(),
        },
    }


def _evolve_coupled_mana_phi(kappa_eff, lambda_phi=0.0, b_tilde=0.2, m_eff=0.8, t_end=45.0, dt=0.02, wide_droplet=False):
    """1D symplectic split-step solver for coupled mana chi and magic field phi."""
    length = 80.0 if wide_droplet else 48.0
    n_pts = 256
    dx = length / n_pts
    x = np.linspace(-0.5 * length, 0.5 * length, n_pts, endpoint=False)
    k = 2.0 * np.pi * np.fft.fftfreq(n_pts, d=dx)
    k2 = k ** 2
    omega_k = np.sqrt(k2 + m_eff ** 2)

    if wide_droplet:
        chi = 2.35 * np.exp(-((x / 6.0) ** 4)) + 0.0j
        phi = 1e-3 * np.exp(-0.08 * (x ** 2))
    else:
        chi = 1.45 * (1.0 / np.cosh(0.95 * x)) + 0.0j
        phi = 0.02 * np.exp(-0.25 * (x ** 2))
    pi_phi = np.zeros_like(phi)

    chi_kin_half = np.exp(-0.25j * k2 * dt)
    cos_half = np.cos(0.5 * omega_k * dt)
    sin_half = np.sin(0.5 * omega_k * dt)

    def linear_half_step(psi, f_val, p_val):
        psi = np.fft.ifft(chi_kin_half * np.fft.fft(psi))
        fk = np.fft.fft(f_val)
        pk = np.fft.fft(p_val)
        fk_new = cos_half * fk + (sin_half / omega_k) * pk
        pk_new = -omega_k * sin_half * fk + cos_half * pk
        return psi, np.fft.ifft(fk_new).real, np.fft.ifft(pk_new).real

    def energies(psi, f_val, p_val):
        dens = np.abs(psi) ** 2
        psik = np.fft.fft(psi)
        fk = np.fft.fft(f_val)
        e_chi_kin = 0.5 * float(np.sum(k2 * (np.abs(psik) ** 2)).real) * dx / n_pts
        e_chi_int = float(np.sum(-0.5 * (dens ** 2) + (b_tilde / 3.0) * (dens ** 3))) * dx
        e_phi_kin = 0.5 * float(np.sum(p_val ** 2)) * dx
        e_phi_grad = 0.5 * float(np.sum(k2 * (np.abs(fk) ** 2)).real) * dx / n_pts
        e_phi_pot = float(np.sum(0.5 * (m_eff ** 2) * (f_val ** 2) + 0.25 * lambda_phi * (f_val ** 4))) * dx
        e_int = 0.5 * kappa_eff * float(np.sum((f_val ** 2) * dens)) * dx
        e_phi_tot = e_phi_kin + e_phi_grad + e_phi_pot
        e_chi_tot = e_chi_kin + e_chi_int
        return e_chi_tot, e_phi_tot, e_int, e_chi_tot + e_phi_tot + e_int

    n_steps = int(round(t_end / dt))
    n_chi_0 = float(np.sum(np.abs(chi) ** 2)) * dx
    ec0, ep0, ei0, et0 = energies(chi, phi, pi_phi)
    times = [0.0]
    e_phi_hist = [ep0]
    e_tot_hist = [et0]
    phi_rms_hist = [float(np.sqrt(np.mean(phi ** 2)))]

    for step in range(1, n_steps + 1):
        chi, phi, pi_phi = linear_half_step(chi, phi, pi_phi)
        dens = np.abs(chi) ** 2
        v_chi = -dens + b_tilde * (dens ** 2) + 0.5 * kappa_eff * (phi ** 2)
        chi = chi * np.exp(-1j * dt * v_chi)
        pi_phi = pi_phi - dt * (lambda_phi * (phi ** 3) + kappa_eff * dens * phi)
        chi, phi, pi_phi = linear_half_step(chi, phi, pi_phi)

        if step % 15 == 0 or step == n_steps:
            ec, ep, ei, et = energies(chi, phi, pi_phi)
            times.append(step * dt)
            e_phi_hist.append(ep)
            e_tot_hist.append(et)
            phi_rms_hist.append(float(np.sqrt(np.mean(phi ** 2))))

    n_chi_f = float(np.sum(np.abs(chi) ** 2)) * dx
    e_drift = max(abs(e - et0) for e in e_tot_hist) / max(abs(et0), 1e-12)
    de_dt = np.gradient(e_phi_hist, times)
    return {
        "times": times,
        "E_phi": e_phi_hist,
        "E_total": e_tot_hist,
        "phi_rms": phi_rms_hist,
        "final_phi": phi.tolist(),
        "final_chi_density": (np.abs(chi) ** 2).tolist(),
        "x": x.tolist(),
        "E_total_initial": float(et0),
        "E_phi_initial": float(ep0),
        "E_phi_final": float(e_phi_hist[-1]),
        "E_phi_max": float(max(e_phi_hist)),
        "peak_power_dEphi_dt": float(np.max(np.abs(de_dt))),
        "norm_drift": float(abs(n_chi_f - n_chi_0) / n_chi_0),
        "energy_drift": float(e_drift),
    }


def run_exp006_mana_to_phi_conversion():
    """Run Experiment 006: parametric & tachyonic mana->phi energy release."""
    control = _evolve_coupled_mana_phi(kappa_eff=0.0, lambda_phi=0.0, b_tilde=0.2, m_eff=0.6, t_end=60.0, dt=0.02, wide_droplet=True)
    parametric = _evolve_coupled_mana_phi(kappa_eff=2.5, lambda_phi=0.2, b_tilde=0.2, m_eff=0.6, t_end=60.0, dt=0.02, wide_droplet=True)
    tachyonic = _evolve_coupled_mana_phi(kappa_eff=-1.5, lambda_phi=1.0, b_tilde=0.2, m_eff=0.8, t_end=45.0, dt=0.02, wide_droplet=False)

    assert control["energy_drift"] < 1e-3 and control["norm_drift"] < 1e-10
    assert abs(control["E_phi_final"] - control["E_phi_initial"]) / control["E_phi_initial"] < 1e-3
    assert parametric["energy_drift"] < 1e-3 and tachyonic["energy_drift"] < 1e-3
    assert parametric["E_phi_max"] > 15.0 * parametric["E_phi_initial"]
    assert tachyonic["E_phi_max"] > 1000.0 * tachyonic["E_phi_initial"]

    # Express relative to initial available mana clump kinetic+internal magnitude
    ref_energy = max(abs(parametric["E_total_initial"]), 1.0)
    return {
        "control_delta_E_phi_rel": float(abs(control["E_phi_final"] - control["E_phi_initial"]) / control["E_phi_initial"]),
        "parametric": parametric,
        "tachyonic": tachyonic,
        "summary": {
            "parametric_phi_energy_gain_factor": float(parametric["E_phi_max"] / parametric["E_phi_initial"]),
            "parametric_phi_energy_fraction_final": float(parametric["E_phi_final"] / ref_energy),
            "parametric_peak_transfer_rate_fraction_per_time": float(parametric["peak_power_dEphi_dt"] / ref_energy),
            "tachyonic_phi_energy_gain_factor": float(tachyonic["E_phi_max"] / tachyonic["E_phi_initial"]),
            "tachyonic_phi_energy_fraction_final": float(tachyonic["E_phi_final"] / ref_energy),
            "max_energy_drift": float(max(control["energy_drift"], parametric["energy_drift"], tachyonic["energy_drift"])),
        },
    }


def run_exp007_lifetimes(n_max_gauss_c):
    """Run Experiment 007: real vs U(1) complex annihilation lifetimes and Model C WKB barrier."""
    hbar_si = 1.054571817e-34
    c_si = 299792458.0
    hbarc_ev_m = 1.973269804e-7
    m_phi_ev = 1e-5

    # 1. Verify analytical 2-body decay dN/dt = -sigma_v * n_0 * N^2 / N_0 against solve_ivp.
    kappa_test = 1e-6
    mass_ev_test = 1e-3
    beta_phi = np.sqrt(1.0 - (m_phi_ev / mass_ev_test) ** 2)
    sigma_v_nat = (kappa_test ** 2) / (64.0 * np.pi * (mass_ev_test ** 2)) * beta_phi
    sigma_v_si = sigma_v_nat * (hbarc_ev_m ** 2) * c_si  # m^3 / s
    n0_si = 1e22  # m^-3
    tau_half_s = 1.0 / (sigma_v_si * n0_si)

    sol = solve_ivp(
        lambda t, y: [-(sigma_v_si * n0_si) * (y[0] ** 2)],
        (0.0, 5.0 * tau_half_s),
        [1.0],
        rtol=1e-12,
        atol=1e-14,
    )
    exact_frac = 1.0 / (1.0 + 5.0)
    ode_err = abs(float(sol.y[0, -1]) - exact_frac)
    assert ode_err < 1e-10, f"Decay ODE mismatch: {ode_err}"

    # Scan kappa for real scalar mana at rho = 1 kg/m^3, M = 1e-3 eV and M = 1 eV
    ev_to_kg = 1.78266192e-36
    kappa_grid = np.geomspace(1e-18, 1e-4, 60)
    real_mana_scan = []
    for mass_ev in (1e-3, 1.0):
        n_dens = 1.0 / (mass_ev * ev_to_kg)
        beta = np.sqrt(1.0 - (m_phi_ev / mass_ev) ** 2)
        rows = []
        for kap in kappa_grid:
            sv_si = ((kap ** 2) / (64.0 * np.pi * (mass_ev ** 2)) * beta) * (hbarc_ev_m ** 2) * c_si
            t_half = 1.0 / (sv_si * n_dens)
            power_w_per_kg = sv_si * n_dens * (c_si ** 2)
            rows.append({"kappa": float(kap), "tau_half_s": float(t_half), "power_W_per_kg": float(power_w_per_kg)})
        real_mana_scan.append({"M_eV": mass_ev, "rows": rows})

    # 2. Model C collective-coordinate WKB tunneling action across the barrier E_C(R)
    wkb_rows = []
    for frac in (0.50, 0.70, 0.85, 0.92, 0.96, 0.99):
        n_val = frac * n_max_gauss_c
        # Find local minimum R_+ and barrier peak R_- from E'(R)=0
        a_k = 0.75 * n_val
        b_g = (n_val ** 2) / (4.0 * np.pi * np.sqrt(2.0 * np.pi))
        c_a = (n_val ** 2) / (2.0 * ((2.0 * np.pi) ** 1.5))
        disc = (2.0 * a_k) ** 2 - 12.0 * b_g * c_a
        r_plus = (2.0 * a_k + np.sqrt(disc)) / (2.0 * b_g)
        r_minus = (2.0 * a_k - np.sqrt(disc)) / (2.0 * b_g)
        e_min = eq.gaussian_energy_components(r_plus, n_val, b_tilde=0.0, gamma_g=1.0)
        e_peak = eq.gaussian_energy_components(r_minus, n_val, b_tilde=0.0, gamma_g=1.0)
        # Inner turning point R_in < R_- where E(R_in) = e_min
        r_in = brentq(lambda r: eq.gaussian_energy_components(r, n_val, 0.0, 1.0) - e_min, 1e-4, r_minus, xtol=1e-10)
        m_eff = 1.5 * n_val
        s_eucl, _ = quad(
            lambda r: np.sqrt(max(0.0, 2.0 * m_eff * (eq.gaussian_energy_components(r, n_val, 0.0, 1.0) - e_min))),
            r_in,
            r_plus,
            epsabs=1e-10,
            epsrel=1e-9,
        )
        wkb_rows.append({
            "N_over_Nmax": frac,
            "R_min_equil": float(r_plus),
            "R_barrier": float(r_minus),
            "R_tunnel_exit": float(r_in),
            "barrier_height": float(e_peak - e_min),
            "WKB_action_dimless": float(s_eucl),
        })

    return {
        "decay_ode_error": float(ode_err),
        "U1_complex_passive_lifetime": "infinite_exact_U1_selection_rule",
        "real_scalar_annihilation": real_mana_scan,
        "model_C_WKB_barrier": wkb_rows,
    }
