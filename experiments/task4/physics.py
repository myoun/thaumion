"""Linear dispersion, hydrostatics, capture and capillary scales."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import i0e, i1e, kve

from experiments.task1.model_a_physics import (
    EV_TO_KG, G_NEWTON, HBARC_EV_M, KB_EV_PER_K, LIGHT_SPEED,
    ModelAParams, exact_relativistic_eos, nr_eos_from_n, saturation_properties,
)

C = LIGHT_SPEED
HBAR_EV_S = HBARC_EV_M / C
SETS = (
    ModelAParams(1.0, 0.01, 10.0, kappa=1e-8, name='A'),
    ModelAParams(1e-4, 0.01, 1e-3, kappa=1e-3, name='B'),
    ModelAParams(1e3, 0.01, 1e4, kappa=1e-6, name='C'),
    ModelAParams(1.0, 0.1, math.sqrt(200.0), kappa=1e-8, name='D'),
)


@dataclass(frozen=True)
class Body:
    name: str
    mass_kg: float
    radius_m: float
    tracer_temperature_k: float

    def potential(self, radius_m):
        x = np.asarray(radius_m) / self.radius_m
        surface = -G_NEWTON * self.mass_kg / self.radius_m
        return surface * np.where(x <= 1, (3 - x*x) / 2, 1 / np.maximum(x, 1))


BODIES = (
    Body('Earth', 5.9722e24, 6.371e6, 300),
    Body('Jupiter', 1.8982e27, 6.9911e7, 165),
    Body('Sun', 1.9885e30, 6.957e8, 5772),
)


def exact_modes(k_ev, mu_ev, stiffness_ev2):
    """Squared frequencies of the phase and amplitude modes without gravity."""
    x = np.asarray(k_ev)**2
    b = stiffness_ev2 + 2 * mu_ev**2
    radical = np.sqrt(b*b + 4 * mu_ev**2 * x)
    upper = x + b + radical
    return x * (x + 2 * stiffness_ev2) / upper, upper


def gpp_frequency_squared(k_rad_m, mass_ev, cs2_m2_s2, density_kg_m3, gravity=True):
    k2 = np.asarray(k_rad_m)**2
    quantum = (HBARC_EV_M * C / (2 * mass_ev))**2
    jeans = 4 * math.pi * G_NEWTON * density_kg_m3 if gravity else 0
    return quantum * k2*k2 + cs2_m2_s2 * k2 - jeans


def instabilities(params, phase, rho_ratio, box_m):
    """Local exact peak and long-wave Newtonian Jeans estimate in a finite box."""
    e = exact_relativistic_eos(params.rho_sat_ev2 * rho_ratio, params.mass_ev,
                               params.lam4_phys, params.c6_ev_m2)
    mu = float(e['mu_rel'])
    a_rel = float(e['rho'] * e['d2V_drho2'])
    cs2 = float(e['cs2']) * C*C
    density = float(e['u_rel']) * EV_TO_KG / HBARC_EV_M**3
    if a_rel < 0:
        k_peak_ev = math.sqrt(-a_rel - a_rel*a_rel / (4 * mu*mu))
        k_peak = k_peak_ev / HBARC_EV_M
        wavelength = 2 * math.pi / k_peak
        rate = math.sqrt(-float(exact_modes(k_peak_ev, mu, a_rel)[0])) / HBAR_EV_S
        seed_mass = math.pi / 6 * wavelength**3 * density
        jeans_edge = None
        box_rate = None
    else:
        k_peak, wavelength, rate, seed_mass = (None,) * 4
        jeans = 4 * math.pi * G_NEWTON * density
        jeans_edge = 2 * math.pi * math.sqrt(cs2 / jeans)
        box_rate = math.sqrt(max(0, jeans - cs2 * (2 * math.pi / box_m)**2))
    b = params.b_eff_ev_m5
    nr = {}
    if b > 0:
        n = rho_ratio * params.a_tree_ev_m2 / (2 * b)
        nr_cs2 = float(nr_eos_from_n(n, params.mass_ev, params.a_tree_ev_m2, b)['cs2_nr']) * C*C
        nr_density = n * params.mass_ev * EV_TO_KG / HBARC_EV_M**3
        nr_q = (HBARC_EV_M * C / (2 * params.mass_ev))**2
        nr_k = math.sqrt(max(0, -nr_cs2 / (2 * nr_q)))
        nr_rate = math.sqrt(max(0, -float(gpp_frequency_squared(nr_k, params.mass_ev, nr_cs2, nr_density))))
        nr = dict(nr_cs2_m2_s2=nr_cs2, nr_k_peak_rad_m=nr_k or None,
                  nr_peak_rate_s_inv=nr_rate)
    gravity_rate = math.sqrt(4 * math.pi * G_NEWTON * density)
    return dict(set=params.name, phase=phase, field_density_over_sat=rho_ratio,
                gravity_to_spin_squared_rate=(gravity_rate / rate)**2 if rate else None,
                charge_density_m3=float(e['n_exact']) / HBARC_EV_M**3,
                cs2_m2_s2=cs2, k_spin_rad_m=k_peak, spin_rate_s_inv=rate,
                spin_time_s=1 / rate if rate else None, seed_wavelength_m=wavelength,
                seed_mass_kg=seed_mass, jeans_time_s=1 / math.sqrt(4 * math.pi * G_NEWTON * density),
                jeans_min_wavelength_m=jeans_edge, box_m=box_m,
                box_jeans_rate_s_inv=box_rate, **nr)


def hydrostatic_profile(params, body, radii, boundary_over_r=1.02):
    """Dense phase with a prescribed free surface and an independent tracer reservoir."""
    radii = np.asarray(radii)
    edge = body.radius_m * boundary_over_r
    phi = body.potential(radii)
    edge_phi = float(body.potential(edge))
    # GR static redshift relation expanded with Newtonian time dilation.
    redshift_ratio = np.sqrt((1 + 2 * edge_phi / C**2) / (1 + 2 * phi / C**2))
    s = saturation_properties(params)
    mu = s['mu_sat_ev'] * redshift_ratio
    ell = params.lam4_phys
    sextic = params.c6_ev_m2
    # Express the small enthalpy difference before solving the quadratic EOS.
    delta_mu2 = s['mu_sat_ev']**2 * (2 * (edge_phi - phi) / C**2) / (1 + 2 * phi / C**2)
    rho = (ell + np.sqrt(np.maximum(0, (ell/2)**2 + 4 * sextic * delta_mu2))) / (2 * sextic)
    dense_n = np.where(radii <= edge, 2 * mu * rho / HBARC_EV_M**3, 0.0)
    # Classical relativistic gas in global thermal equilibrium. The fugacity
    # reported here is the maximum occupancy per charge-carrying momentum state.
    kbt = KB_EV_PER_K * body.tracer_temperature_k
    x_inf = params.mass_ev / kbt
    lapse = np.sqrt(1 + 2 * phi / C**2)
    phase_space_inf = params.mass_ev**2 * kbt * kve(2, x_inf) / (2 * math.pi**2 * HBARC_EV_M**3)
    fugacity_inf = min(1e-3, 1e-3 * s['n_sat_m3'] / phase_space_inf)
    fugacity = fugacity_inf * np.exp(-x_inf * (2 * phi / C**2) / (1 + lapse))
    phase_space = phase_space_inf * kve(2, x_inf*lapse) / (lapse * kve(2, x_inf))
    return dense_n, phase_space*fugacity, fugacity


def capture_scales(body, v_inf_m_s=30_000):
    """Surface-energy loss threshold for a central, single effective pass."""
    v_escape_sq = -2 * float(body.potential(body.radius_m))
    f = 1 + v_escape_sq / v_inf_m_s**2
    # Homogeneous sphere, one central path and an effective proton-mass target.
    column_m2 = 3 * body.mass_kg / (2 * math.pi * body.radius_m**2 * 1.67262e-27)
    log_loss = 0.5 * math.log1p(v_inf_m_s**2 / v_escape_sq)
    crossing_s = 2 * body.radius_m / math.sqrt(v_escape_sq + v_inf_m_s**2)
    return dict(body=body.name, incoming_m_s=v_inf_m_s, focus_cross_section_factor=f,
                unbound_surface_density_factor=math.sqrt(f),
                minimum_fractional_energy_loss=1/f, crossing_s=crossing_s,
                target_column_m2=column_m2, momentum_loss_sigma_m2=log_loss / column_m2,
                drag_rate_s_inv=log_loss / crossing_s)


def capillary_rate(k_radius, capillary_time_s):
    x = np.asarray(k_radius)
    squared = x * (1 - x*x) * i1e(x) / i0e(x)
    return np.sqrt(np.maximum(0, squared)) / capillary_time_s


def morphology(params):
    s = saturation_properties(params)
    radius = 30 * s['delta_surf_10_90_m']
    mu = s['mu_sat_ev']
    density = s['rho_mass_eff_kg_m3']
    tension = s['sigma_surf_J_m2']
    time = math.sqrt(density * radius**3 / tension)
    grid = np.linspace(0.001, 1, 3000)
    rate = capillary_rate(grid, time)
    imax = int(np.argmax(rate))
    laplace = tension / radius
    pinning_ev = laplace / s['n_sat_m3'] / 1.602176634e-19
    rotation = 2 * math.pi / 86400
    return dict(set=params.name, radius_m=radius, cutoff_wavelength_m=2*math.pi*radius,
                fastest_wavelength_m=2*math.pi*radius/grid[imax], breakup_efold_s=1/rate[imax],
                capillary_time_s=time, daily_rotation_times_capillary=rotation*time,
                shear_rate_capillary_s_inv=1/time, inertial_speed_capillary_m_s=radius/time,
                pinning_energy_ev=pinning_ev, pinning_over_binding=pinning_ev/(params.mass_ev-mu),
                elastic_response_at_pinning=laplace/s['K_sat_Pa'])
