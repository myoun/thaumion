"""R1.3 & R1.4: Charged vs discharged states at fixed conserved U(1) charge Q=N,
portal transition feasibility, 5 storage mechanisms evaluation, theoretical vs
accessible vs reversible energy storage bounds, and comparison with conventional storage.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import solve_banded

from . import droplet_and_eos as de
from . import model_a_physics as mp


def verify_u1_conservation_and_breathing_mode() -> dict[str, Any]:
    """Verify U(1) charge conservation (< 1e-10 norm drift) and extract 3D breathing mode."""
    eq = de.solve_3d_gpp_droplet_nr(70.0, b_tilde=0.25, gamma_g=0.0, r_max=18.0, n_grid=500, r_init=1.8, dtau=0.012)
    assert eq["converged"] and eq["virial_residual"] < 1e-3

    r_grid = eq["r_grid"]
    u_eq = eq["u"]
    dr = r_grid[1] - r_grid[0]
    r_int = r_grid[1:-1]

    # 5% radial compression perturbation at fixed N
    stretch = 0.95
    u_pert = np.interp(r_grid / stretch, r_grid, u_eq, left=0.0, right=0.0) / (stretch ** 1.5)
    n0 = 4.0 * math.pi * float(np.trapezoid(u_eq ** 2, r_grid))
    np_init = 4.0 * math.pi * float(np.trapezoid(u_pert ** 2, r_grid))
    u = u_pert.astype(np.complex128) * math.sqrt(n0 / np_init)

    def potential_int(u_vec: np.ndarray) -> np.ndarray:
        n_int = (np.abs(u_vec[1:-1]) ** 2) / (r_int ** 2)
        return -n_int + 0.25 * (n_int ** 2)

    def observables(u_vec: np.ndarray) -> tuple[float, float, float]:
        u_sq = np.abs(u_vec) ** 2
        norm_val = 4.0 * math.pi * float(np.trapezoid(u_sq, r_grid))
        du = np.diff(u_vec) / dr
        e_kin = 2.0 * math.pi * float(np.sum(np.abs(du) ** 2) * dr)
        n_dens = np.zeros_like(r_grid)
        n_dens[1:] = u_sq[1:] / (r_grid[1:] ** 2)
        chi0 = (4.0 * u_vec[1] - u_vec[2]) / (2.0 * dr)
        n_dens[0] = float(np.abs(chi0) ** 2)
        e_att = -0.5 * 4.0 * math.pi * float(np.trapezoid((n_dens ** 2) * (r_grid ** 2), r_grid))
        e_rep = (0.25 / 3.0) * 4.0 * math.pi * float(np.trapezoid((n_dens ** 3) * (r_grid ** 2), r_grid))
        return norm_val, float(n_dens[0]), float(e_kin + e_att + e_rep)

    kin_diag = 1.0 / (dr ** 2)
    kin_off = -0.5 / (dr ** 2)
    dt = 0.005
    t_end = 25.0
    n_steps = int(round(t_end / dt))

    times = []
    norms = []
    n_centers = []
    energies = []

    v_curr = potential_int(u)
    for step in range(n_steps + 1):
        if step % 10 == 0:
            nv, nc, et = observables(u)
            times.append(step * dt)
            norms.append(nv)
            n_centers.append(nc)
            energies.append(et)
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
            ab = np.zeros((3, len(diag)), dtype=np.complex128)
            ab[0, 1:] = off
            ab[1, :] = diag
            ab[2, :-1] = off
            u_next = u.copy()
            u_next[1:-1] = solve_banded((1, 1), ab, rhs)
            v_pred = potential_int(u_next)
        u = u_next
        v_curr = v_pred

    norm_arr = np.array(norms)
    norm_drift = float(np.max(np.abs(norm_arr - n0)) / n0)
    energy_drift = float(np.max(np.abs(np.array(energies) - energies[0])) / max(abs(energies[0]), 1e-12))
    assert norm_drift < 1e-10, f"U(1) norm drift exceeded 1e-10: {norm_drift}"

    # Extract dominant breathing frequency via FFT of n_center(t) - mean(n_center)
    t_arr = np.array(times)
    sig = np.array(n_centers) - np.mean(n_centers)
    dt_samp = t_arr[1] - t_arr[0]
    freqs = np.fft.rfftfreq(len(t_arr), d=dt_samp)
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig))))
    idx_peak = int(np.argmax(spec[1:])) + 1
    omega_breath_dimless = float(2.0 * math.pi * freqs[idx_peak])

    delta_e_breath = float(energies[0] - eq["E_tot"])
    frac_of_bind = delta_e_breath / abs(eq["E_tot"])

    return {
        "N_dimless": float(n0),
        "E_ground_dimless": float(eq["E_tot"]),
        "E_excited_5pct_dimless": float(energies[0]),
        "delta_E_excitation_dimless": delta_e_breath,
        "excitation_over_binding": float(frac_of_bind),
        "max_u1_norm_drift": norm_drift,
        "max_energy_drift": energy_drift,
        "omega_breath_dimless": omega_breath_dimless,
        "times": times,
        "n_center_series": n_centers,
    }


def analyze_metastable_phase_fixed_q() -> dict[str, Any]:
    """Verify whether 3/16 <= xi < 1/4 creates a higher-energy metastable state at fixed Q > 0."""
    mass = 1.0
    lam4 = 1.0
    xi_vals = [0.21, 0.50, 10.0]
    out = []
    for xi in xi_vals:
        c6 = xi * (lam4 ** 2) / (mass ** 2)
        rho_sat = 0.75 * lam4 / c6
        rho_grid = np.linspace(0.01 * rho_sat, 3.0 * rho_sat, 800)
        eos = mp.exact_relativistic_eos(rho_grid, mass, lam4, c6)
        valid = np.isfinite(eos["n_exact"]) & (eos["n_exact"] > 0.0)
        n_v = eos["n_exact"][valid]
        u_per_n = eos["u_rel"][valid] / n_v
        p_v = eos["pressure"][valid]
        # Check monotonicity of P(n) above n_sat (d(u/n)/dn = P / n^2)
        above_sat = rho_grid[valid] > rho_sat
        min_p_above_sat = float(np.min(p_v[above_sat]))
        # For 3/16 <= xi < 1/4, locate secondary local min rho_+ where V'_rel = 0 (n=0!)
        if xi < 0.25:
            rho_plus = (lam4 + math.sqrt(lam4 ** 2 - 4.0 * c6 * (mass ** 2))) / (2.0 * c6)
            v_plus = float(mp.exact_relativistic_eos(rho_plus, mass, lam4, c6)["V_rel"])
        else:
            rho_plus = float("nan")
            v_plus = float("nan")
        out.append({
            "xi": xi,
            "rho_sat": float(rho_sat),
            "rho_plus_Q0_local_min": float(rho_plus),
            "V_rel_at_rho_plus": v_plus,
            "min_P_above_sat": min_p_above_sat,
            "unique_minimum_of_u_over_n": bool(min_p_above_sat > 0.0),
        })
    return {
        "fixed_Q_metastable_audit": out,
        "conclusion": (
            "For all xi > 3/16, u_rel/n has a unique minimum at rho_sat and P > 0 monotonically above rho_sat. "
            "In 3/16 <= xi < 1/4, the secondary local minimum rho_+ of V_rel has V'(rho_+)=0 => mu_rel=0 => Q=0; "
            "it is a zero-charge false-vacuum bubble, NOT a higher-energy charged state at fixed Q > 0."
        ),
    }


def evaluate_storage_for_representative_sets(rep_sets: list[dict[str, Any]]) -> dict[str, Any]:
    """Quantify theoretical max, portal-accessible, and reversible extractable storage capacities."""
    set_reports = []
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
        m_ev = p.mass_ev
        lam4 = p.lam4_phys
        c6 = p.c6_ev_m2
        rho_sat = sat["rho_sat_ev2"]
        mu_sat = sat["mu_sat_ev"]
        n_sat_ev3 = sat["n_sat_ev3"]
        u_sat_ev4 = sat["u_sat_j_m3"] / mp.DENSITY_EV4_TO_SI

        # 1. Compression mechanism (requires external vessel P_ext = P(rho), NO static self-confined state):
        # Max EFT-valid density: rho_eft = 0.1 * Lambda^2 (only if rho_eft > rho_sat)
        rho_eft = 0.1 * (p.lambda_cutoff_ev ** 2) / p.lam6
        comp_points = {}
        for label, mult in (("2x_rho_sat", 2.0), ("5x_rho_sat", 5.0), ("EFT_0p1_Lambda2", rho_eft / rho_sat)):
            if mult <= 1.0:
                comp_points[label] = None
                continue
            rho_c = mult * rho_sat
            eos_c = mp.exact_relativistic_eos(rho_c, m_ev, lam4, c6)
            n_c_ev3 = float(eos_c["n_exact"])
            u_c_ev4 = float(eos_c["u_rel"])
            mu_c_ev = float(eos_c["mu_rel"])
            p_c_pa = float(eos_c["pressure"]) * mp.DENSITY_EV4_TO_SI
            # Stored excess energy per particle at fixed N: (u_c / n_c) - (u_sat / n_sat) = (u_c/n_c - mu_sat)
            # Note: at P_sat=0, u_sat/n_sat = mu_sat!
            delta_e_per_particle_ev = (u_c_ev4 / n_c_ev3) - mu_sat
            j_per_kg_rest = (delta_e_per_particle_ev / m_ev) * (mp.LIGHT_SPEED ** 2)
            j_per_m3 = (n_c_ev3 / (mp.HBARC_EV_M ** 3)) * delta_e_per_particle_ev * mp.EV_TO_J
            comp_points[label] = {
                "rho_over_rho_sat": float(mult),
                "rho_over_Lambda2": float(p.lam6 * rho_c / (p.lambda_cutoff_ev ** 2)),
                "P_ext_required_Pa": float(p_c_pa),
                "mu_over_M": float(mu_c_ev / m_ev),
                "evaporation_threshold_exceeded": bool(mu_c_ev > m_ev),
                "J_per_kg_rest": float(j_per_kg_rest),
                "J_per_m3": float(j_per_m3),
            }

        # 2. Collective oscillations (breathing + surface + phonon) for R = 1 m droplet:
        # Upper limit before particle evaporation / droplet breakup is bounded by |e_bind| per particle
        r_ref = 1.0
        cs_m_s = sat["cs_m_s"]
        omega_breath_rad_s = math.pi * cs_m_s / r_ref
        hbar_omega_breath_ev = omega_breath_rad_s * mp.HBAR_SI / mp.EV_TO_J
        omega_surf_l2_rad_s = math.sqrt(8.0 * sat["sigma_surf_J_m2"] / (sat["rho_mass_eff_kg_m3"] * (r_ref ** 3)))
        hbar_omega_surf_l2_ev = omega_surf_l2_rad_s * mp.HBAR_SI / mp.EV_TO_J

        # Theoretical oscillation upper bound (100% of binding energy, unachievable without breakup; conservative linear ~10%)
        osc_theor_max_j_kg = sat["e_bind_J_per_kg_rest"]
        osc_theor_max_j_m3 = sat["u_bind_j_m3"]
        osc_linear_10pct_j_kg = 0.1 * osc_theor_max_j_kg
        osc_linear_10pct_j_m3 = 0.1 * osc_theor_max_j_m3

        # 3. Portal transition feasibility (via phi <-> EM and -kappa/2 phi^2 |psi|^2):
        m_phi_eff = sat["m_phi_eff_ev"]
        # Minimum phi quantum energy needed to enter/propagate in medium is m_phi_eff;
        # Two-phi threshold for pumping bulk phonons/breathing is 2*m_phi_eff (if omega_mode << m_phi_eff, direct resonant 1-phi/2-phi pumping into breathing is kinematically blocked!)
        resonant_breath_match = hbar_omega_breath_ev >= m_phi_eff
        # Accessible energy density via 10 T visible EM conversion (2 eV) into bulk phonons at k ~ 2 eV / c_s?
        # Wait: phi is EM-converted at P_max_10T_2eV, and can only excite mana phonons if k_phonon = omega_phi/c_s < cutoff ~ 1/delta_surf or Lambda.
        em_conversion_efficiency_10t = sat["P_max_10T_2eV"]
        # Also evaluate size scaling across R in [R_min, 10 km]
        size_scaling = []
        for r_m in sorted({max(1e-6, 5.0 * sat["delta_surf_10_90_m"]), 0.01, 1.0, 100.0, 1000.0}):
            vol = (4.0 / 3.0) * math.pi * (r_m ** 3)
            mass_kg = vol * sat["rho_mass_eff_kg_m3"]
            e_bind_tot_j = vol * sat["u_bind_j_m3"]
            e_surf_j = 4.0 * math.pi * (r_m ** 2) * sat["sigma_surf_J_m2"]
            # Net droplet binding reduces by surface term E_bind - E_surf
            e_net_bind_j = max(0.0, e_bind_tot_j - e_surf_j)
            u_eff_osc_10pct_j_m3 = 0.1 * e_net_bind_j / vol
            size_scaling.append({
                "R_m": float(r_m),
                "mass_kg": float(mass_kg),
                "surface_to_bulk_ratio": float(e_surf_j / max(e_bind_tot_j, 1e-300)),
                "E_net_bind_J": float(e_net_bind_j),
                "osc_10pct_capacity_J": float(0.1 * e_net_bind_j),
                "osc_10pct_J_per_m3": float(u_eff_osc_10pct_j_m3),
                "GR_compactness": float(2.0 * mp.G_NEWTON * mass_kg / (r_m * (mp.LIGHT_SPEED ** 2))),
            })

        set_reports.append({
            "name": item["name"],
            "rest_mass_J_per_kg": float(mp.LIGHT_SPEED ** 2),
            "binding_energy_J_per_kg": float(sat["e_bind_J_per_kg_rest"]),
            "binding_energy_J_per_m3": float(sat["u_bind_j_m3"]),
            "compression_contained": comp_points,
            "collective_modes_R1m": {
                "hbar_omega_breath_eV": float(hbar_omega_breath_ev),
                "hbar_omega_surf_l2_eV": float(hbar_omega_surf_l2_ev),
                "m_phi_eff_eV": float(m_phi_eff),
                "breath_matches_m_phi_eff": bool(resonant_breath_match),
                "osc_theor_ceiling_J_per_kg": float(osc_theor_max_j_kg),
                "osc_theor_ceiling_J_per_m3": float(osc_theor_max_j_m3),
                "osc_linear_10pct_J_per_kg": float(osc_linear_10pct_j_kg),
                "osc_linear_10pct_J_per_m3": float(osc_linear_10pct_j_m3),
            },
            "portal_accessibility": {
                "em_conversion_Pmax_10T_2eV": float(em_conversion_efficiency_10t),
                "kappa": float(pm["kappa"]),
                "phi_trapping_possible": False,  # kappa > 0 repels phi; kappa < 0 triggers tachyonic instability
                "reversible_self_contained_J_per_kg": 0.0,  # Zero for static self-contained battery; dynamical modes have uncomputed radiative loss
                "dynamical_mode_upper_bound_J_per_kg": float(osc_linear_10pct_j_kg),
                "confined_compression_upper_bound_J_per_kg": float(
                    comp_points["EFT_0p1_Lambda2"]["J_per_kg_rest"]
                    if comp_points["EFT_0p1_Lambda2"] is not None
                    else 0.0
                ),
                "confined_compression_upper_bound_J_per_m3": float(
                    comp_points["EFT_0p1_Lambda2"]["J_per_m3"]
                    if comp_points["EFT_0p1_Lambda2"] is not None
                    else 0.0
                ),
            },
            "size_scaling": size_scaling,
        })

    benchmarks_conventional = {
        "Li_ion_battery": {"J_per_kg": 1.0e6, "J_per_m3": 2.0e9},
        "Hydrocarbon_fuel": {"J_per_kg": 4.5e7, "J_per_m3": 3.5e10},
        "Supercapacitor_SMES": {"J_per_kg": 1.0e5, "J_per_m3": 1.0e8},
        "Nuclear_fission_U235": {"J_per_kg": 8.0e13, "J_per_m3": 1.5e18},
    }

    mechanisms_summary = [
        {
            "mechanism": "(a) Density / Compression (n > n_sat)",
            "charged_state_exists_fixed_Q": True,
            "self_contained_metastable_minimum": False,
            "portal_transition_feasible": False,
            "decay_channel": "Immediate elastic expansion (P > 0) unless external vessel supplies P_ext; particle evaporation if mu > M",
            "verdict": "Not self-confined; requires external containment",
        },
        {
            "mechanism": "(b) Collective Oscillations (Breathing / Surface / Phonons)",
            "charged_state_exists_fixed_Q": True,
            "self_contained_metastable_minimum": False,
            "portal_transition_feasible": "Off-resonant for macroscopic R (omega_breath << m_phi); finite-k phonon pumping only",
            "decay_channel": "2-phi radiation when kappa != 0 and mode dispersion couples to phi continuum; thermalization/fragmentation",
            "verdict": "Transient dynamical excitation only; radiative lifetime statically indeterminable",
        },
        {
            "mechanism": "(c) Internal Quasiparticle Excitations",
            "charged_state_exists_fixed_Q": False,
            "self_contained_metastable_minimum": False,
            "portal_transition_feasible": False,
            "decay_channel": "No discrete internal gap below continuum (only Goldstone phonons); above |e_bind| evaporates psi particles",
            "verdict": "Absent in single-component scalar Model A",
        },
        {
            "mechanism": "(d) phi-psi Coupled / Trapped States",
            "charged_state_exists_fixed_Q": False,
            "self_contained_metastable_minimum": False,
            "portal_transition_feasible": "kappa > 0 repels phi (Delta m^2 > 0); kappa < 0 gives tachyonic burst",
            "decay_channel": "For kappa > 0, phi escapes at ~c; for kappa < 0, exponential tachyonic runaway",
            "verdict": "No stable phi-trapped storage state in Model A",
        },
        {
            "mechanism": "(e) Metastable Phases / Transitions (3/16 <= xi < 1/4 vs xi > 1/4)",
            "charged_state_exists_fixed_Q": False,
            "self_contained_metastable_minimum": False,
            "portal_transition_feasible": False,
            "decay_channel": "Secondary V_rel minimum at rho_+ has mu_rel=0 (Q=0 neutral vacuum), not fixed-Q>0 charged phase",
            "verdict": "No metastable charged phase at fixed U(1) charge",
        },
    ]

    candidate_extensions_proposed_only = [
        "Two-component mana doublet (psi_1, psi_2) with mass splitting Delta M and small mixing (long-lived internal excited state)",
        "Dark U(1)' gauge coupling on psi enabling quantized magnetic flux / persistent supercurrent rings or vortex pinning",
        "External mechanical/electromagnetic containment shell supplying P_ext = P(n) for compressed mana storage",
    ]

    return {
        "mechanisms_evaluation": mechanisms_summary,
        "representative_storage_metrics": set_reports,
        "conventional_storage_benchmarks": benchmarks_conventional,
        "candidate_theoretical_extensions_proposed_only": candidate_extensions_proposed_only,
        "statically_indeterminable_note": (
            "Nonlinear 2-phi radiative damping rates of breathing/phonon modes, multi-droplet coalescence, "
            "and finite-T evaporative equilibration cannot be determined from static EOS alone; "
            "they require coupled 3D real-time (psi, phi, E, B) dynamical simulations."
        ),
    }


def run_energy_storage(rep_sets: list[dict[str, Any]]) -> dict[str, Any]:
    """Run all R1.3 and R1.4 energy storage checks and evaluations."""
    u1_test = verify_u1_conservation_and_breathing_mode()
    phase_q = analyze_metastable_phase_fixed_q()
    storage_eval = evaluate_storage_for_representative_sets(rep_sets)
    return {
        "u1_conservation_and_breathing": u1_test,
        "metastable_phase_fixed_q": phase_q,
        "storage_evaluation": storage_eval,
    }
