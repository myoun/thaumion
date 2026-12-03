"""Task 2 data reuse and local bulk optics for the Task 6 environments."""

import cmath
import math

from experiments.task6 import atomic_molecular_recheck as atom

EV_MASS_G = 1.782661921e-33
FIELDS_T = (50e-6, 1.0, 10.0)
PHASE_FLOOR = 1e-6
FRACTION_FLOOR = 1e-6

REAL = {
    'CAST': {'g_GeV_inv': 6.6e-11, 'mass_upper_eV': 0.02,
             'source': 'https://doi.org/10.1038/nphys4109', 'scope': 'Solar production and helioscope conversion, 95% CL'},
    'HB': {'g_GeV_inv': 6.6e-11, 'source': 'https://doi.org/10.1103/PhysRevLett.113.191302',
           'scope': 'Light free-streaming particle and globular cluster stellar evolution, 95% CL'},
    'MICROSCOPE': {'eta_Ti_Pt': -1.5e-15, 'eta_stat': 2.3e-15, 'eta_sys': 1.5e-15,
                   'source': 'https://doi.org/10.1103/PhysRevLett.129.121102',
                   'scope': 'Composition-dependent acceleration toward Earth; no universal mapping to kappa'},
    'short_range_gravity': {'range_excluded_um_for_alpha_1': 38.6,
                           'source': 'https://doi.org/10.1103/PhysRevLett.124.101101',
                           'scope': 'Single Yukawa template; not the two-scalar loop potential'},
    'DM_self_scatter': {'comparison_cm2_g': 1.0, 'source': 'https://doi.org/10.1086/521392',
                        'scope': 'Order-of-magnitude cluster benchmark if mana is the dominant dark matter'},
}


def vacuum_conversion(g, field_t, omega, length_m, mass_sq):
    strength = g * atom.TESLA_EV2 * field_t
    splitting = math.hypot(strength, mass_sq / (2 * omega))
    if splitting == 0:
        return 0.0, 0.0
    maximum = (strength / splitting) ** 2
    return maximum * math.sin(splitting * length_m / (2 * atom.HBARC)) ** 2, maximum


def optics_row(medium, shift, g, field, omega, length=1.0):
    """Local transverse modes (mu_r=1), with an interface-free forward envelope."""
    n = complex(medium['n_real'], medium['kappa_ext'])
    mass_sq = atom.MASS ** 2 + shift
    if mass_sq <= 0:
        raise ValueError('optical background must have positive scalar mass squared')
    s = g * field * atom.TESLA_EV2 / omega
    d = (n - 1) * (n + 1) + mass_sq / omega ** 2
    step = 2 * s * s / (d * (1 + cmath.sqrt(1 + 4 * s * s / (d * d)))) if d else abs(s)
    dn = step / (cmath.sqrt(n * n + step) + n)
    phase = omega * length * dn.real / atom.HBARC
    delta_tau = 2 * omega * length * dn.imag / atom.HBARC
    tau = 2 * omega * length * n.imag / atom.HBARC
    p_envelope = None
    if mass_sq < omega ** 2 and n.imag < 1e-5:
        n_phi = math.sqrt(1 - mass_sq / omega ** 2)
        mixing = abs(s * omega) / (2 * math.sqrt(n.real * n_phi))
        mismatch = omega * d.real / (n.real + n_phi)
        splitting = math.hypot(mismatch, 2 * mixing)
        ceiling = (2 * mixing / splitting) ** 2 if splitting else 0.0
        p_envelope = min(ceiling, (mixing * length / atom.HBARC) ** 2)
    return {'medium': medium['key'], 'delta_m2_eV2': shift, 'mass_sq_eV2': mass_sq,
            'B_T': field, 'length_m': length, 'delta_n_parallel_minus_perp': dn.real,
            'delta_extinction_parallel_minus_perp': dn.imag,
            'phase_rad': phase, 'phase_ellipticity_small_signal_rad': phase / 2,
            'absorption_rotation_small_signal_rad': delta_tau / 4,
            'delta_bulk_attenuation_m_inv': delta_tau / length, 'unmixed_optical_depth': tau,
            'lossless_forward_conversion_envelope': p_envelope,
            'conversion_rotation_envelope_rad': (math.atan(p_envelope / (1 + math.sqrt(1 - p_envelope)) ** 2)
                                                 if p_envelope is not None else None),
            'phase_crosses_benchmark': abs(phase) >= PHASE_FLOOR and tau < 10,
            'loss_envelope_crosses_benchmark': p_envelope is not None and p_envelope >= FRACTION_FLOOR,
            'mode_mixing_over_detuning': abs(s / d) if d else None,
            'ordinary_opaque_for_path': tau >= 10}


def set_constraints(item):
    params = item['params']
    sat = item['saturation']
    m, lam, cutoff, kappa = (params[key] for key in ('M_eV', 'lam4_phys', 'Lambda_eV', 'kappa'))
    c6 = params['lam6'] / cutoff ** 2
    xi = c6 * m ** 2 / lam ** 2
    rho = 3 * lam / (4 * c6)
    u = rho * (2 * c6 * rho - lam)
    mu_sq = m ** 2 - lam * rho + c6 * rho ** 2
    cs2 = u / (2 * mu_sq + u)
    sigma_per_mass = lam ** 2 * atom.HBARC ** 2 * 1e4 / (32 * math.pi * m ** 3 * EV_MASS_G)
    return {'set': item['name'].split('_')[1], 'M_eV': m, 'lambda4': lam,
            'Lambda_eV': cutoff, 'lambda6': params['lam6'], 'kappa': kappa, 'xi': xi,
            'rho_eV2': rho, 'rho_over_Lambda_sq': rho / cutoff ** 2,
            'cs2_sat': cs2, 'delta_m2_eV2': kappa * rho,
            'minimum_kappa_nontachyonic': -atom.MASS ** 2 / rho,
            'vacuum_stable_at_phi_zero': xi >= 3 / 16,
            'causal_sat_branch': 0 < cs2 < 1, 'task1_core_eft_valid': item['constraints']['core_valid'],
            'shift_error_eV2': abs(kappa * rho - sat['delta_m2_phi_exact_ev2']),
            'cs2_error': abs(cs2 - sat['cs2_sat']),
            'tree_DM_sigma_over_mass_cm2_g': sigma_per_mass}


def mana_constraint_slice(mass, lam, cutoff, kappa, lam6):
    c6 = lam6 / cutoff ** 2
    xi = c6 * mass ** 2 / lam ** 2
    rho = 3 * lam / (4 * c6)
    delta = kappa * rho
    return {'M_eV': mass, 'lambda4': lam, 'Lambda_eV': cutoff, 'lambda6': lam6, 'kappa': kappa,
            'xi': xi, 'rho_sat_eV2': rho, 'delta_m2_eV2': delta,
            'vacuum_stable_at_phi_zero': xi >= 3 / 16, 'strict_saturation_causality': xi > 3 / 16,
            'phi_nontachyonic_at_saturation': atom.MASS ** 2 + delta > 0,
            'quartic_perturbative_4pi': lam <= 4 * math.pi,
            'saturation_density_EFT_0p1': rho / cutoff ** 2 <= 0.1,
            'M_over_Lambda': mass / cutoff,
            'portal_c6_natural_10pct': abs(kappa) ** 3 / (64 * math.pi ** 2 * atom.MASS ** 2) < 0.1 * c6,
            'negative_portal_requires_field_domain': kappa < 0}


def theoretical_row(mass, g, delta, hardy, omega, length):
    mass_sq = mass ** 2 + delta
    optical = None
    if mass_sq > 0:
        optical = vacuum_conversion(g, 50e-6, omega, length, mass_sq)[1]
    return {'m_phi_eV': mass, 'g_GeV_inv': g * 1e9, 'delta_m2_eV2': delta,
            'hardy_coupling_pass': abs(g) * atom.matter.ELECTRON_MASS_EV < hardy,
            'nontachyonic': mass_sq > 0, 'em_vertex_2eV_perturbative': abs(g) * omega < 1,
            'near_relativistic_scalar_at_2eV': 0 < mass_sq < 0.01 * omega ** 2,
            'earth_vacuum_conversion_ceiling_relativistic_proxy': optical if 0 < mass_sq < 0.01 * omega ** 2 else None}
