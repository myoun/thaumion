"""Scalar resonances and fixed-charge liquid-shell mechanics."""

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import spherical_jn

from experiments.task1.model_a_physics import (
    DENSITY_EV4_TO_SI, EV_TO_J, EV_TO_KG, HBARC_EV_M, MASS_PHI_EV,
    ModelAParams, exact_relativistic_eos,
)

HBAR_EV_S = HBARC_EV_M / 299792458.0
SETS = {
    'A': ModelAParams(1, .01, 10, kappa=1e-8),
    'B': ModelAParams(1e-4, .01, 1e-3, kappa=1e-3),
    'C': ModelAParams(1e3, .01, 1e4, kappa=1e-6),
    'D': ModelAParams(1, .1, math.sqrt(200), kappa=1e-8),
}


def interface(params):
    lam4, c6 = params.lam4_phys, params.c6_ev_m2
    length = 4 * math.sqrt(c6) / (math.sqrt(3) * lam4)
    sigma = 3 * math.sqrt(3) * lam4**2 / (32 * c6**1.5)
    return length, sigma


def eos(params, rho):
    return exact_relativistic_eos(rho, params.mass_ev, params.lam4_phys, params.c6_ev_m2)


def step_modes(radius, delta, geometry='sphere'):
    """Infinite-barrier-width modes, sorted by radial/longitudinal order."""
    aperture = radius * math.sqrt(delta)
    first = math.pi if geometry == 'sphere' else math.pi / 2
    count = max(0, math.ceil((aperture + math.pi / 2) / first) - 1)
    modes = []
    for index in range(1, count + 1):
        target = index * first
        root = brentq(lambda x: x + math.asin(min(1.0, x / aperture)) - target,
                      max(0, target - math.pi / 2), min(target, aperture))
        modes.append(root / radius)
    return modes


def log_transmission(k, q, thickness):
    depth = q * thickness
    log_sinh = depth + math.log(-math.expm1(-2 * depth)) - math.log(2)
    log_ratio = 2 * (math.log((q*q+k*k) / (2*k*q)) + log_sinh)
    return -float(np.logaddexp(0, log_ratio))


def leakage(radius, thickness, delta):
    k = step_modes(radius, delta)[0]
    q = math.sqrt(delta - k*k)
    omega = math.hypot(MASS_PHI_EV, k)
    log_t = log_transmission(k, q, thickness)
    # Group delay includes the reflection phase derivative of the thick step.
    log_rate = log_t + math.log(k / (2 * omega * (radius + 1/q)))
    return k, q, omega, log_t, log_rate


def outgoing_mode(radius, thickness, delta):
    """Complex l=0 pole of the finite spherical step in vacuum."""
    from scipy.optimize import root

    k, q, omega, _, log_rate = leakage(radius, thickness, delta)
    width_scale = math.exp(log_rate) * omega / (2*k)

    def residual(shift):
        z = k + width_scale * complex(*shift)
        decay = np.sqrt(delta-z*z)
        tail = np.exp(-2*decay*thickness)
        # At the inner edge the ratio of growing to decaying exponentials is b.
        b = tail * (decay + 1j*z) / (decay - 1j*z)
        # Subtract the real step root analytically to resolve narrow poles.
        dz = width_scale * complex(*shift)
        dangle = np.sin(dz*radius) / (np.sin(z*radius)*np.sin(k*radius))
        dq = -(z+k)*dz/(decay+q)
        difference = dz/np.tan(k*radius) - z*dangle + dq - 2*decay*b/(1+b)
        return [difference.real/width_scale, difference.imag/width_scale]

    solved = root(residual, [0, -1])
    if np.linalg.norm(residual(solved.x)) > 1e-7:
        raise RuntimeError('Outgoing resonance root did not converge')
    return float(-solved.x[1]), float(solved.x[0] * width_scale * k/omega)


def shape_factor(ell):
    x = math.pi
    return 2 + x * spherical_jn(ell, x, derivative=True) / spherical_jn(ell, x)


def shell(params, radius, thickness):
    """Leading hard-wall equilibrium and Hessian at fixed Noether charge and action."""
    outer = radius + thickness
    volume = 4*np.pi/3 * thickness * (outer**2+outer*radius+radius**2)
    ell_wall, sigma = interface(params)
    sat = params.rho_sat_ev2
    max_rho = min(.1 * params.lambda_cutoff_ev**2, params.lam4_phys/params.c6_ev_m2)
    if eos(params, max_rho)['pressure'] < 2*sigma/outer:
        return None
    rho = brentq(lambda ratio: eos(params, sat*ratio)['pressure'] / (2*sigma/outer) - 1,
                 1, max_rho/sat, xtol=2e-15) * sat
    state = eos(params, rho)
    pressure = float(state['pressure'])
    bulk = float(state['K_thermo'])
    n = float(state['n_exact'])
    k_hard = math.pi/radius
    omega_hard = math.hypot(MASS_PHI_EV, k_hard)
    required = 2*sigma/radius + pressure
    action = 4*np.pi * radius**3 * required * omega_hard / k_hard**2
    v_gradient = 4*np.pi * np.array([-radius**2, outer**2])
    curvature = np.diag([8*np.pi*sigma+8*np.pi*radius*pressure
                         + 4*np.pi*radius*required*(3-k_hard**2/omega_hard**2),
                         -8*np.pi*sigma])
    curvature += bulk/volume * np.outer(v_gradient, v_gradient)
    # Use a basis tangent/normal to fixed wall volume to avoid stiff cancellation.
    normal = v_gradient/np.linalg.norm(v_gradient)
    tangent = normal[::-1]*np.array([1, -1])
    inner = 8*np.pi*sigma+8*np.pi*radius*pressure + 4*np.pi*radius*required*(3-k_hard**2/omega_hard**2)
    tangent_curvature = inner*tangent[0]**2 - 8*np.pi*sigma*tangent[1]**2
    trace = float(np.trace(curvature))
    determinant = -inner*8*np.pi*sigma + bulk/volume*(v_gradient@v_gradient)*tangent_curvature
    low = 2*determinant/(trace + math.sqrt(max(0.0, trace**2-4*determinant)))
    return {
        'rho_fraction_cutoff': rho/params.lambda_cutoff_ev**2, 'rho_ev2': rho,
        'chemical_ev': float(state['mu_rel']), 'pressure_ev4': pressure,
        'required_pressure_ev4': required, 'bulk_ev4': bulk, 'action': action,
        'charge': n*volume, 'sigma_ev3': sigma, 'wall_length_ev_inv': ell_wall,
        'energy_j': action*omega_hard*EV_TO_J,
        'mass_kg': float(state['u_rel'])*volume*EV_TO_KG,
        'rest_mass_energy_j': params.mass_ev*n*volume*EV_TO_J,
        'bulk_binding_j': float(-state['u_nr_excess'])*volume*EV_TO_J,
        'energy_density_j_m3': action*omega_hard/(4*np.pi/3*outer**3)*DENSITY_EV4_TO_SI,
        'monopole_soft_ev3': low, 'monopole_stiff_ev3': trace-low,
        'quadrupole_inner_ev': 4*np.pi*sigma*radius**2*2 + action*k_hard**2/omega_hard*shape_factor(2),
        'quadrupole_outer_ev': 4*np.pi*sigma*outer**2*2,
    }


def fixed_volume_energy_change(radius, thickness, state, displacement):
    """Exact finite-amplitude monopole energy difference along constant wall volume."""
    outer = radius + thickness
    new_radius = radius*(1+displacement)
    new_outer = (outer**3 + radius**3*displacement*(3+displacement*(3+displacement)))**(1/3)
    omega = math.hypot(MASS_PHI_EV, math.pi/radius)
    next_omega = math.hypot(MASS_PHI_EV, math.pi/new_radius)
    surface = 4*math.pi*state['sigma_ev3']*((new_radius-radius)*(new_radius+radius)
                                          + (new_outer-outer)*(new_outer+outer))
    return surface + state['action']*(next_omega-omega)


def quadrupole_energy_change(radius, thickness, state, displacement, order=12):
    """Volume-preserving P2 distortion of the inner interface at fixed outer radius."""
    from scipy.special import eval_legendre

    angle, weight = np.polynomial.legendre.leggauss(4*order)
    distortion = 1 + displacement*eval_legendre(2, angle)
    scale = np.dot(weight/2, distortion**3)**(-1/3)
    boundary = distortion*scale
    slope = 3*displacement*angle*scale*np.sqrt(1-angle**2)
    area_change = np.dot(weight/2, boundary*np.hypot(boundary, slope))-1
    degrees = np.arange(0, order+1, 2)
    harmonics = eval_legendre(degrees[:, None], angle)
    projection = harmonics*weight

    def residual(wavenumber):
        columns = spherical_jn(degrees[:, None], wavenumber*boundary)*harmonics
        matrix = projection@columns.T
        return matrix[0, 0]-matrix[0, 1:]@np.linalg.solve(matrix[1:, 1:], matrix[1:, 0])

    root = brentq(residual, 2.9, 3.4)
    initial = math.hypot(MASS_PHI_EV, np.pi/radius)
    final = math.hypot(MASS_PHI_EV, root/radius)
    return (4*np.pi*state['sigma_ev3']*radius**2*area_change + state['action']*(final-initial), root)
