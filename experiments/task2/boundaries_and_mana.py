"""Boundary scattering, Snell refraction, stratified/inhomogeneous media,
waveguide confinement, and independent mana-background (Delta m_phi^2) effects.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from . import DEFAULT_G_EV_INV, DEFAULT_M_PHI_EV, HBARC_EV_M, TESLA_EV_SQUARED
from .coupled_medium_solver import (
    LayerSpec,
    Polarization,
    _select_forward_sqrt,
    solve_multilayer_scattering,
)
from .media_properties import (
    MediumModel,
    make_conductor_copper,
    make_dielectric_silica,
    make_plasma,
    make_vacuum,
    passive_sqrt,
)


def oblique_interface_scattering(
    medium1: MediumModel,
    medium2: MediumModel,
    theta1_deg: float,
    omega_ev: float = 2.0,
    b1_tesla: float = 0.0,
    b2_tesla: float = 10.0,
    polarization: Polarization = "TE",
    incident_channel: Literal["gamma", "phi"] = "gamma",
    delta_m_phi_sq_1: float = 0.0,
    delta_m_phi_sq_2: float = 0.0,
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    g_ev_inv: float = DEFAULT_G_EV_INV,
) -> dict[str, float | bool | str]:
    """Solve exact oblique-incidence 4-component interface with Snell refraction & momentum jump."""
    eps1 = medium1.eps_tilde(omega_ev)
    mu1 = medium1.mu_tilde(omega_ev)
    eps2 = medium2.eps_tilde(omega_ev)
    mu2 = medium2.mu_tilde(omega_ev)

    n1_em = passive_sqrt(eps1 * mu1)
    n2_em = passive_sqrt(eps2 * mu2)
    m1_sq = m_phi_ev**2 + delta_m_phi_sq_1
    m2_sq = m_phi_ev**2 + delta_m_phi_sq_2
    k1_phi = _select_forward_sqrt(omega_ev**2 - m1_sq)
    k2_phi = _select_forward_sqrt(omega_ev**2 - m2_sq)
    n1_phi = k1_phi / omega_ev
    n2_phi = k2_phi / omega_ev

    theta1_rad = np.deg2rad(theta1_deg)
    k_inc = (n1_em.real * omega_ev) if incident_channel == "gamma" else (n1_phi.real * omega_ev)
    kx_ev = float(k_inc * np.sin(theta1_rad))

    # Snell refraction angles in medium 2
    sin_th2_gamma = kx_ev / max(n2_em.real * omega_ev, 1e-30)
    sin_th2_phi = kx_ev / max(n2_phi.real * omega_ev, 1e-30) if n2_phi.real > 0 else float("inf")
    tir_gamma = abs(sin_th2_gamma) > 1.0
    tir_phi = abs(sin_th2_phi) > 1.0
    theta2_gamma_deg = float(np.rad2deg(np.arcsin(np.clip(sin_th2_gamma, -1.0, 1.0)))) if not tir_gamma else 90.0
    theta2_phi_deg = float(np.rad2deg(np.arcsin(np.clip(sin_th2_phi, -1.0, 1.0)))) if not tir_phi else 90.0

    # For TM polarization at oblique incidence, in-plane B0 = (B0, 0, 0) gives cos(theta) projection
    port1 = LayerSpec(medium=medium1, thickness_m=0.0, b_tesla=b1_tesla, delta_m_phi_sq_ev2=delta_m_phi_sq_1)
    port2 = LayerSpec(medium=medium2, thickness_m=0.0, b_tesla=b2_tesla, delta_m_phi_sq_ev2=delta_m_phi_sq_2)

    res = solve_multilayer_scattering(
        port1,
        [],
        port2,
        omega_ev=omega_ev,
        kx_ev=kx_ev,
        polarization=polarization,
        incident_channel=incident_channel,
        m_phi_ev=m_phi_ev,
        g_ev_inv=g_ev_inv,
    )

    return {
        "polarization": polarization,
        "incident_channel": incident_channel,
        "theta1_deg": float(theta1_deg),
        "kx_ev": kx_ev,
        "n1_em": float(n1_em.real),
        "n2_em": float(n2_em.real),
        "n1_phi": float(n1_phi.real),
        "n2_phi": float(n2_phi.real),
        "theta2_gamma_deg": theta2_gamma_deg,
        "theta2_phi_deg": theta2_phi_deg,
        "tir_gamma": bool(tir_gamma),
        "tir_phi": bool(tir_phi),
        "R_em": res.R_gamma_gamma,
        "R_phi": res.R_gamma_phi,
        "T_em": res.T_gamma_gamma,
        "T_phi": res.T_gamma_phi,
        "energy_flux_residual": res.energy_flux_residual,
        "momentum_z_residual": res.momentum_z_residual,
        "momentum_x_residual": res.momentum_x_residual,
        "surface_force_z_norm": res.surface_force_z,
        "surface_force_x_norm": res.surface_force_x,
        "magnet_force_z_norm": res.magnet_force_z,
    }


def phi_penetration_ordinary_matter(
    omega_ev: float = 2.0,
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    g_ev_inv: float = DEFAULT_G_EV_INV,
) -> list[dict[str, float | str]]:
    """Quantify extreme penetration of phi through opaque Cu and thick Silica barriers."""
    from .media_properties import make_water

    vac = make_vacuum()
    cu = make_conductor_copper()
    water = make_water()
    silica = make_dielectric_silica()

    scenarios = [
        ("Cu_1um_B0", cu, 1e-6, 0.0),
        ("Cu_1um_B10T", cu, 1e-6, 10.0),
        ("Cu_1mm_B50uT", cu, 1e-3, 5e-5),
        ("Cu_1mm_B10T", cu, 1e-3, 10.0),
        ("Cu_1m_B10T", cu, 1.0, 10.0),
        ("Water_100m_B10T", water, 100.0, 10.0),
        ("Silica_100m_B10T", silica, 100.0, 10.0),
    ]
    rows: list[dict[str, float | str]] = []
    for label, med, thick_m, b_t in scenarios:
        port = LayerSpec(medium=vac, thickness_m=0.0, b_tesla=0.0)
        wall = LayerSpec(medium=med, thickness_m=thick_m, b_tesla=b_t)
        res_phi = solve_multilayer_scattering(
            port, [wall], port, omega_ev=omega_ev, polarization="TE", incident_channel="phi",
            m_phi_ev=m_phi_ev, g_ev_inv=g_ev_inv,
        )
        res_gam = solve_multilayer_scattering(
            port, [wall], port, omega_ev=omega_ev, polarization="TE", incident_channel="gamma",
            m_phi_ev=m_phi_ev, g_ev_inv=g_ev_inv,
        )
        rows.append({
            "scenario": label,
            "medium": med.key,
            "thickness_m": thick_m,
            "B_tesla": b_t,
            "phi_T_phi": res_phi.T_gamma_phi,
            "phi_R_phi": res_phi.R_gamma_phi,
            "phi_T_gamma_converted": res_phi.T_gamma_gamma,
            "phi_absorbed_fraction": res_phi.absorbed_fraction,
            "phi_attenuation_1_minus_T": float(max(0.0, 1.0 - res_phi.T_gamma_phi)),
            "gamma_T_gamma": res_gam.T_gamma_gamma,
            "gamma_R_gamma": res_gam.R_gamma_gamma,
            "gamma_absorbed_fraction": res_gam.absorbed_fraction,
            "energy_residual_phi": res_phi.energy_flux_residual,
            "momentum_residual_phi": res_phi.momentum_z_residual,
        })
    return rows


def quasi_phase_matching_multilayer(
    medium: MediumModel,
    n_periods_list: tuple[int, ...] = (1, 2, 5, 10, 20, 40),
    omega_ev: float = 2.0,
    b_tesla: float = 10.0,
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    g_ev_inv: float = DEFAULT_G_EV_INV,
) -> list[dict[str, float | int]]:
    """Periodic alternating-polarity (+B0, -B0) QPM stack matched to L_coh."""
    from .coupled_medium_solver import solve_coupled_dispersion

    disp = solve_coupled_dispersion(medium, omega_ev=omega_ev, b_tesla=b_tesla, m_phi_ev=m_phi_ev, g_ev_inv=g_ev_inv)
    l_coh = disp.coherence_length_m
    port = LayerSpec(medium=medium, thickness_m=0.0, b_tesla=0.0)
    rows: list[dict[str, float | int]] = []
    for n_per in n_periods_list:
        layers: list[LayerSpec] = []
        for _ in range(n_per):
            layers.append(LayerSpec(medium=medium, thickness_m=l_coh, b_tesla=+b_tesla))
            layers.append(LayerSpec(medium=medium, thickness_m=l_coh, b_tesla=-b_tesla))
        res = solve_multilayer_scattering(
            port, layers, port, omega_ev=omega_ev, polarization="TE", incident_channel="gamma",
            m_phi_ev=m_phi_ev, g_ev_inv=g_ev_inv, quad_order=16,
        )
        # Uniform-B comparison of same total length 2*n_per*l_coh
        res_uniform = solve_multilayer_scattering(
            port, [LayerSpec(medium=medium, thickness_m=2.0 * n_per * l_coh, b_tesla=b_tesla)], port,
            omega_ev=omega_ev, polarization="TE", incident_channel="gamma",
            m_phi_ev=m_phi_ev, g_ev_inv=g_ev_inv, quad_order=16,
        )
        rows.append({
            "n_periods": int(n_per),
            "total_length_m": float(2.0 * n_per * l_coh),
            "l_coh_m": float(l_coh),
            "T_gamma_phi_QPM": res.T_gamma_phi,
            "T_gamma_phi_uniform": res_uniform.T_gamma_phi,
            "qpm_enhancement_factor": float(res.T_gamma_phi / max(res_uniform.T_gamma_phi, 1e-300)),
            "energy_residual": res.energy_flux_residual,
        })
    return rows


def inhomogeneous_plasma_resonance_crossing(
    length_m: float = 20.0,
    omega_ev: float = 2.0,
    b_tesla: float = 15.0,
    wp_min_ev: float = 0.2e-3,
    wp_max_ev: float = 1.5e-3,
    nu_c_ev: float = 1e-9,
    n_slices_list: tuple[int, ...] = (100, 200),
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    delta_m_phi_sq: float = 1e-6,
    g_ev_inv: float = DEFAULT_G_EV_INV,
) -> dict[str, object]:
    """Compare exact stratified S-matrix, inhomogeneous 2-mode ODE, and Landau-Zener."""
    m_eff_sq = m_phi_ev**2 + delta_m_phi_sq
    wp_sq_min = wp_min_ev**2
    wp_sq_max = wp_max_ev**2
    slope_wp_sq_per_m = (wp_sq_max - wp_sq_min) / length_m
    slope_wp_sq_nat = slope_wp_sq_per_m * HBARC_EV_M

    # Landau-Zener analytic prediction:
    # gamma_LZ = (g*B0/2)^2 / |d(Delta k)/dz| = omega * (g*B0)^2 / (2 * |d(wp^2)/dz|)
    g_b = g_ev_inv * b_tesla * TESLA_EV_SQUARED
    gamma_lz = (omega_ev * (g_b**2)) / (2.0 * abs(slope_wp_sq_nat))
    p_landau_zener = float(1.0 - np.exp(-2.0 * np.pi * gamma_lz))

    # 2-mode inhomogeneous DOP853 ODE cross-check across z in [0, length_m]
    length_nat = length_m / HBARC_EV_M
    k_phi = float(np.sqrt(omega_ev**2 - m_eff_sq))

    def ode_rhs(z_nat: float, state: np.ndarray) -> np.ndarray:
        frac = z_nat / length_nat
        wp_sq_z = wp_sq_min + frac * (wp_sq_max - wp_sq_min)
        eps_z = 1.0 - wp_sq_z / (omega_ev * (omega_ev + 1j * nu_c_ev))
        k_gam_z = _select_forward_sqrt(eps_z * (omega_ev**2))
        omega_mix = 0.5 * g_b * np.sqrt((omega_ev**2) / (k_gam_z * k_phi))
        H_z = np.array([[k_gam_z - k_phi, omega_mix], [omega_mix, 0.0 + 0j]], dtype=np.complex128)
        return 1j * (H_z @ state)

    sol_ode = solve_ivp(
        ode_rhs,
        (0.0, length_nat),
        np.array([1.0 + 0j, 0.0j]),
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    p_ode = float(abs(sol_ode.y[1, -1]) ** 2)

    # Exact 4-component S-matrix discretization convergence study
    smatrix_runs = []
    for n_sl in n_slices_list:
        dz = length_m / n_sl
        left_med = make_plasma(omega_p_ev=wp_min_ev, nu_c_ev=nu_c_ev, name_suffix="in")
        right_med = make_plasma(omega_p_ev=wp_max_ev, nu_c_ev=nu_c_ev, name_suffix="out")
        left_port = LayerSpec(medium=left_med, thickness_m=0.0, b_tesla=0.0, delta_m_phi_sq_ev2=delta_m_phi_sq)
        right_port = LayerSpec(medium=right_med, thickness_m=0.0, b_tesla=0.0, delta_m_phi_sq_ev2=delta_m_phi_sq)
        layers = []
        for idx in range(n_sl):
            frac = (idx + 0.5) / n_sl
            wp_mid = float(np.sqrt(wp_sq_min + frac * (wp_sq_max - wp_sq_min)))
            med_mid = make_plasma(omega_p_ev=wp_mid, nu_c_ev=nu_c_ev, name_suffix=f"slice_{idx}")
            layers.append(LayerSpec(medium=med_mid, thickness_m=dz, b_tesla=b_tesla, delta_m_phi_sq_ev2=delta_m_phi_sq))
        res = solve_multilayer_scattering(
            left_port, layers, right_port, omega_ev=omega_ev, polarization="TE", incident_channel="gamma",
            m_phi_ev=m_phi_ev, g_ev_inv=g_ev_inv, quad_order=8,
        )
        smatrix_runs.append({
            "n_slices": int(n_sl),
            "T_gamma_phi": res.T_gamma_phi,
            "T_gamma_gamma": res.T_gamma_gamma,
            "R_gamma_gamma": res.R_gamma_gamma,
            "absorbed_fraction": res.absorbed_fraction,
            "energy_residual": res.energy_flux_residual,
        })

    finest_smat = smatrix_runs[-1]["T_gamma_phi"]
    prev_smat = smatrix_runs[0]["T_gamma_phi"] if len(smatrix_runs) > 1 else finest_smat
    return {
        "length_m": float(length_m),
        "b_tesla": float(b_tesla),
        "gamma_landau_zener": float(gamma_lz),
        "P_landau_zener": p_landau_zener,
        "P_2mode_ode": p_ode,
        "P_4comp_smatrix_finest": float(finest_smat),
        "discretization_diff": float(abs(finest_smat - prev_smat)),
        "rel_diff_smatrix_vs_ode": float(abs(finest_smat - p_ode) / max(p_ode, 1e-30)),
        "rel_diff_smatrix_vs_lz": float(abs(finest_smat - p_landau_zener) / max(p_landau_zener, 1e-30)),
        "smatrix_runs": smatrix_runs,
    }


def mana_background_dispersion_scan(
    delta_m2_grid: np.ndarray | None = None,
    omega_ev: float = 2.0,
    b_tesla: float = 10.0,
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    g_ev_inv: float = DEFAULT_G_EV_INV,
) -> list[dict[str, float | str]]:
    """Scan independent mana-induced mass shift Delta m_phi^2 in [-1e-9, 1e0] eV^2."""
    from .coupled_medium_solver import evaluate_medium_slab

    if delta_m2_grid is None:
        neg_part = -np.geomspace(1e-9, 1e-12, 16)
        pos_part = np.geomspace(1e-12, 1.0, 49)
        delta_m2_grid = np.concatenate((neg_part, [0.0], pos_part))

    vac = make_vacuum()
    rows: list[dict[str, float | str]] = []
    # Reference slab length: vacuum L_50 at 10 T (~8.11 m)
    l_ref = 8.107870515998862
    g_b = g_ev_inv * b_tesla * TESLA_EV_SQUARED

    for dm2 in delta_m2_grid:
        m_eff_sq = (m_phi_ev**2) + float(dm2)
        if m_eff_sq < 0.0:
            regime = "tachyonic_instability"
            k_phi_re = float(np.sqrt(omega_ev**2 - m_eff_sq))
            k_phi_im = 0.0
            tach_rate = float(np.sqrt(-m_eff_sq))
        elif m_eff_sq > omega_ev**2:
            regime = "evanescent_cutoff"
            k_phi_re = 0.0
            k_phi_im = float(np.sqrt(m_eff_sq - omega_ev**2))
            tach_rate = 0.0
        else:
            regime = "propagating"
            k_phi_re = float(np.sqrt(omega_ev**2 - m_eff_sq))
            k_phi_im = 0.0
            tach_rate = 0.0

        mismatch = abs(m_eff_sq) / (2.0 * omega_ev)
        p_max_approx = float((g_b**2) / (g_b**2 + mismatch**2)) if m_eff_sq <= omega_ev**2 else 0.0

        # Evaluate 4-component S-matrix across L_ref
        if regime == "propagating":
            res = evaluate_medium_slab(
                vac, l_ref, omega_ev=omega_ev, b_tesla=b_tesla, m_phi_ev=m_phi_ev,
                delta_m_phi_sq_ev2=float(dm2), g_ev_inv=g_ev_inv, matched_ports=False,
            )
            t_gp = res.T_gamma_phi
            r_gp = res.R_gamma_phi
            e_res = res.energy_flux_residual
        else:
            # Vacuum port (m_phi) -> mana slab (m_eff_sq) -> vacuum port (m_phi)
            port = LayerSpec(medium=vac, thickness_m=0.0, b_tesla=0.0, delta_m_phi_sq_ev2=0.0)
            slab = LayerSpec(medium=vac, thickness_m=l_ref, b_tesla=b_tesla, delta_m_phi_sq_ev2=float(dm2))
            res = solve_multilayer_scattering(
                port, [slab], port, omega_ev=omega_ev, polarization="TE", incident_channel="gamma",
                m_phi_ev=m_phi_ev, g_ev_inv=g_ev_inv,
            )
            t_gp = res.T_gamma_phi
            r_gp = res.R_gamma_phi
            e_res = res.energy_flux_residual

        rows.append({
            "delta_m_phi_sq_ev2": float(dm2),
            "m_eff_sq_ev2": float(m_eff_sq),
            "regime": regime,
            "k_phi_real_ev": k_phi_re,
            "k_phi_imag_ev": k_phi_im,
            "tachyonic_growth_rate_ev": tach_rate,
            "P_max_vacuum_formula": p_max_approx,
            "T_gamma_phi_Lref": float(t_gp),
            "R_gamma_phi_Lref": float(r_gp),
            "energy_residual": float(e_res),
        })
    return rows


def mana_interface_and_waveguide_trapping(
    omega_ev: float = 1e-3,
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    g_ev_inv: float = DEFAULT_G_EV_INV,
) -> dict[str, object]:
    """Analyze reflection/tunneling at a mana barrier and bound waveguide modes for phi.

    Uses omega = 1e-3 eV (THz/FIR) as a clean demonstration where a mana shift
    Delta m_phi^2 ~ 1e-5 eV^2 exceeds omega^2 = 1e-6 eV^2 (repulsive barrier / cladding).
    Also tests oblique-angle TIR trapping of phi inside a low-mana channel.
    """
    vac = make_vacuum()

    # 1. Step reflection & slab tunneling across a repulsive mana barrier (Delta m^2 = 2e-6 eV^2 > omega^2)
    dm2_barrier = 2.0 * (omega_ev**2)
    kappa_barrier_ev = float(np.sqrt((m_phi_ev**2 + dm2_barrier) - omega_ev**2))
    delta_evan_m = HBARC_EV_M / kappa_barrier_ev
    port_vac = LayerSpec(medium=vac, thickness_m=0.0, b_tesla=0.0, delta_m_phi_sq_ev2=0.0)

    barrier_scan = []
    for factor in (0.1, 0.5, 1.0, 2.0, 5.0):
        thick_m = float(factor * delta_evan_m)
        barrier = LayerSpec(medium=vac, thickness_m=thick_m, b_tesla=0.0, delta_m_phi_sq_ev2=dm2_barrier)
        res = solve_multilayer_scattering(
            port_vac, [barrier], port_vac, omega_ev=omega_ev, polarization="TE", incident_channel="phi",
            m_phi_ev=m_phi_ev, g_ev_inv=g_ev_inv,
        )
        barrier_scan.append({
            "thickness_over_delta": float(factor),
            "thickness_m": thick_m,
            "R_phi_phi": res.R_gamma_phi,
            "T_phi_phi": res.T_gamma_phi,
            "energy_residual": res.energy_flux_residual,
        })

    # 2. Symmetric 3-layer mana waveguide trapping:
    # Cladding (mana barrier dm2_clad = 2e-6 eV^2) | Core (vacuum dm2 = 0, thickness d) | Cladding
    # Exact guided mode eigenvalue for even TE-like scalar mode:
    # tan(k_z * d / 2) = kappa_clad / k_z  where k_z^2 + k_x^2 = omega^2 - m_phi^2,
    # kappa_clad^2 = m_clad^2 - (omega^2 - k_x^2).
    core_thickness_m = 2.0e-3  # 2 mm channel
    d_nat = core_thickness_m / HBARC_EV_M
    k0_phi = float(np.sqrt(omega_ev**2 - m_phi_ev**2))
    k_clad_sq = omega_ev**2 - (m_phi_ev**2 + dm2_barrier)  # negative here (< 0)

    # Scan kx_ev in (max(0, sqrt(k_clad_sq)), k0_phi) for even guided modes
    def even_mode_eq(kz: float) -> float:
        kx_sq = k0_phi**2 - kz**2
        kappa = float(np.sqrt(max(0.0, (m_phi_ev**2 + dm2_barrier) + kx_sq - omega_ev**2)))
        return float(kz * np.tan(0.5 * kz * d_nat) - kappa)

    guided_modes = []
    # Even modes: tan(0.5 * kz * d_nat) = kappa / kz, branches [(2m)*pi/d, (2m+1)*pi/d)
    # Odd modes: -cot(0.5 * kz * d_nat) = kappa / kz, branches [(2m+1)*pi/d, (2m+2)*pi/d)
    m_branch = 0
    while (2 * m_branch * np.pi / d_nat) < k0_phi and m_branch < 10:
        lo_e = (2 * m_branch) * np.pi / d_nat + 1e-9
        hi_e = min((2 * m_branch + 0.9999) * np.pi / d_nat, k0_phi * 0.9999)
        if lo_e < hi_e:
            try:
                if even_mode_eq(lo_e) * even_mode_eq(hi_e) < 0.0:
                    kz_root = float(brentq(even_mode_eq, lo_e, hi_e, xtol=1e-13))
                    kx_root = float(np.sqrt(k0_phi**2 - kz_root**2))
                    guided_modes.append({
                        "mode_index": int(2 * m_branch),
                        "parity": "even",
                        "kz_core_ev": kz_root,
                        "kx_guided_ev": kx_root,
                        "n_eff_phi": float(kx_root / omega_ev),
                    })
            except ValueError:
                pass
        lo_o = (2 * m_branch + 1.0) * np.pi / d_nat + 1e-9
        hi_o = min((2 * m_branch + 1.9999) * np.pi / d_nat, k0_phi * 0.9999)
        if lo_o < hi_o:
            try:
                odd_eq = lambda kz: float(-kz / np.tan(0.5 * kz * d_nat) - np.sqrt(max(0.0, (m_phi_ev**2 + dm2_barrier) + (k0_phi**2 - kz**2) - omega_ev**2)))
                if odd_eq(lo_o) * odd_eq(hi_o) < 0.0:
                    kz_root = float(brentq(odd_eq, lo_o, hi_o, xtol=1e-13))
                    kx_root = float(np.sqrt(k0_phi**2 - kz_root**2))
                    guided_modes.append({
                        "mode_index": int(2 * m_branch + 1),
                        "parity": "odd",
                        "kz_core_ev": kz_root,
                        "kx_guided_ev": kx_root,
                        "n_eff_phi": float(kx_root / omega_ev),
                    })
            except ValueError:
                pass
        m_branch += 1

    # 3. Transverse Fabry-Perot resonant tunneling across [Vac | Mana Wall | Vac Core | Mana Wall | Vac]
    # Exact quasi-bound transmission resonance condition: kz * d_nat - 2 * arctan(kappa / kz) = n * pi
    d_wall = 1.5 * delta_evan_m
    wall = LayerSpec(medium=vac, thickness_m=d_wall, b_tesla=0.0, delta_m_phi_sq_ev2=dm2_barrier)
    core = LayerSpec(medium=vac, thickness_m=core_thickness_m, b_tesla=0.0, delta_m_phi_sq_ev2=0.0)
    m_clad_sq = m_phi_ev**2 + dm2_barrier
    def fp_phase_res(w_val: float) -> float:
        kz_c = np.sqrt(max(0.0, w_val**2 - m_phi_ev**2))
        kap = np.sqrt(max(0.0, m_clad_sq - w_val**2))
        return float(kz_c * d_nat - 2.0 * np.arctan2(kap, kz_c) - 2.0 * np.pi)
    w_fp_res = float(brentq(fp_phase_res, 0.5e-3, 1.3e-3, xtol=1e-14))
    w_scan = np.concatenate((np.linspace(0.5e-3, 1.35e-3, 61), [w_fp_res]))
    cavity_t_phi = []
    for w_val in w_scan:
        res_cav = solve_multilayer_scattering(
            port_vac, [wall, core, wall], port_vac, omega_ev=float(w_val),
            polarization="TE", incident_channel="phi", m_phi_ev=m_phi_ev, g_ev_inv=g_ev_inv,
        )
        cavity_t_phi.append(res_cav.T_gamma_phi)

    return {
        "omega_ev": float(omega_ev),
        "delta_m2_barrier_ev2": float(dm2_barrier),
        "evanescent_length_m": float(delta_evan_m),
        "barrier_scan": barrier_scan,
        "core_thickness_m": float(core_thickness_m),
        "guided_modes": guided_modes,
        "cavity_peak_T_phi": float(max(cavity_t_phi)),
        "cavity_min_T_phi": float(min(cavity_t_phi)),
    }


def plasma_vs_mana_competition(
    omega_ev: float = 2.0,
    b_tesla: float = 10.0,
    length_m: float = 8.107870515998862,
    nu_c_ev: float = 1e-10,
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    g_ev_inv: float = DEFAULT_G_EV_INV,
) -> dict[str, object]:
    """Explore plasma omega_p^2 vs mana m_phi^2 + Delta m_phi^2 resonance restoration."""
    from .coupled_medium_solver import evaluate_medium_slab

    # Case A: Over-dense plasma relative to bare m_phi (wp = 1e-3 eV >> m_phi = 1e-5 eV)
    # Without mana (Delta m^2 = 0), conversion is strongly suppressed.
    # With mana Delta m^2 = wp^2 - m_phi^2 = 1e-6 - 1e-10 eV^2, phase matching is restored!
    wp_dense = 1e-3
    plasma_dense = make_plasma(omega_p_ev=wp_dense, nu_c_ev=nu_c_ev, name_suffix="dense_1meV")
    dm2_exact_res = wp_dense**2 - m_phi_ev**2

    dm2_sweep = np.concatenate((
        [0.0],
        dm2_exact_res * np.linspace(0.95, 1.05, 41),
        np.geomspace(1e-10, 1e-4, 25),
    ))
    dm2_sweep = np.unique(np.sort(dm2_sweep))

    sweep_rows = []
    for dm2 in dm2_sweep:
        res = evaluate_medium_slab(
            plasma_dense, length_m, omega_ev=omega_ev, b_tesla=b_tesla,
            m_phi_ev=m_phi_ev, delta_m_phi_sq_ev2=float(dm2), g_ev_inv=g_ev_inv, matched_ports=True,
        )
        sweep_rows.append({
            "delta_m_phi_sq_ev2": float(dm2),
            "T_gamma_phi": res.T_gamma_phi,
            "absorbed_fraction": res.absorbed_fraction,
            "energy_residual": res.energy_flux_residual,
        })

    res_no_mana = evaluate_medium_slab(
        plasma_dense, length_m, omega_ev=omega_ev, b_tesla=b_tesla,
        m_phi_ev=m_phi_ev, delta_m_phi_sq_ev2=0.0, g_ev_inv=g_ev_inv, matched_ports=True,
    )
    res_restored = evaluate_medium_slab(
        plasma_dense, length_m, omega_ev=omega_ev, b_tesla=b_tesla,
        m_phi_ev=m_phi_ev, delta_m_phi_sq_ev2=dm2_exact_res, g_ev_inv=g_ev_inv, matched_ports=True,
    )

    # Verify exact 90% vacuum suppression root at B0=10 T, omega=2 eV (SPEC.md line 72):
    # m_eff_90^2 = 2 * omega * g * B0 / 3
    g_b = g_ev_inv * b_tesla * TESLA_EV_SQUARED
    m_eff_sq_90_analytic = 2.0 * omega_ev * g_b / 3.0
    dm2_90_analytic = m_eff_sq_90_analytic - m_phi_ev**2

    return {
        "wp_dense_ev": float(wp_dense),
        "delta_m2_resonance_ev2": float(dm2_exact_res),
        "P_without_mana": float(res_no_mana.T_gamma_phi),
        "P_with_resonant_mana": float(res_restored.T_gamma_phi),
        "restoration_enhancement": float(res_restored.T_gamma_phi / max(res_no_mana.T_gamma_phi, 1e-300)),
        "m_eff_sq_90pct_analytic_ev2": float(m_eff_sq_90_analytic),
        "delta_m2_90pct_analytic_ev2": float(dm2_90_analytic),
        "sweep": sweep_rows,
    }


__all__ = [
    "oblique_interface_scattering",
    "phi_penetration_ordinary_matter",
    "quasi_phase_matching_multilayer",
    "inhomogeneous_plasma_resonance_crossing",
    "mana_background_dispersion_scan",
    "mana_interface_and_waveguide_trapping",
    "plasma_vs_mana_competition",
]
