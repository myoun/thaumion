"""Classical exchange and a specified low-momentum scattering benchmark."""

import math

from scipy.integrate import quad
from scipy.special import erf

from experiments.task6 import atomic_molecular_recheck as atom

EV_J = 1.602176634e-19
ATOMIC_MASS = 931.49410372e6
AVOGADRO = 6.02214076e23
# Density [kg/m3], molar mass [g/mol], illustrative formula-unit charge sum.
MEDIA = {'air_N2': (1.204, 28.014, 14), 'water_H2O': (998, 18.015, 10),
         'crust_SiO2': (2650, 60.084, 30), 'metal_Cu': (8960, 63.546, 29)}


def portal_potential_force(kappa, mass, phi, derivative):
    """Return the energy and force in eV and eV squared, respectively."""
    return kappa * phi ** 2 / (4 * mass), -kappa * phi * derivative / (2 * mass)


def classical_mode(kappa, mass, phi_mass_sq, e_field, b_field, q, x):
    """Prescribed E*B = E0 B0 sin(qx) and constant homogeneous mana."""
    amplitude = atom.COUPLING * e_field * b_field / (q * q + phi_mass_sq)
    phi = amplitude * math.sin(q * x)
    derivative = q * amplitude * math.cos(q * x)
    potential, force = portal_potential_force(kappa, mass, phi, derivative)
    mass_shift = kappa * phi ** 2 / (2 * mass ** 2)
    backreaction = (atom.COUPLING * b_field) ** 2 / (q * q + phi_mass_sq)
    return {'phi_eV': phi, 'V_eV': potential, 'F_N': force * EV_J / atom.HBARC,
            'relative_mass_sq_shift': mass_shift, 'magnetic_backreaction_indicator': backreaction,
            'weak_probe_1pct': abs(mass_shift) < 0.01 and backreaction < 0.01}


def enclosed_charge(x):
    if abs(x) < 1e-3:
        return math.sqrt(2 / math.pi) * x ** 3 * (1 / 3 - x * x / 10 + x ** 4 / 56)
    return erf(x / math.sqrt(2)) - math.sqrt(2 / math.pi) * x * math.exp(-x * x / 2)


def hydrogen_dipole(kappa, mass, b_t, intrinsic, radial_limit=24):
    """Leading m_phi,eff*a0 -> 0 Green function, evaluated on the axis at r=a0."""
    radius = atom.BOHR
    nuclear_width = atom.SIGMA / radius
    moment = atom.matter.CHARGE / (2 * atom.matter.ELECTRON_MASS_EV)

    def source(y):
        electron = -math.expm1(-2 * y) - 2 * y * (1 + y) * math.exp(-2 * y)
        field_e = atom.matter.CHARGE * (enclosed_charge(y / nuclear_width) - electron) / (4 * math.pi * (radius * y) ** 2)
        field_b = b_t * atom.TESLA_EV2
        if intrinsic:
            field_b += 2 * moment / (4 * math.pi * radius ** 3 * (1 + y * y) ** 1.5)
        return atom.COUPLING * field_e * field_b

    inner = quad(lambda y: y ** 3 * source(y), 0, 1, points=[10 * nuclear_width], epsabs=1e-14)[0]
    outer = quad(source, 1, radial_limit, epsabs=1e-14)[0]
    phi = radius ** 2 * (inner + outer) / 3
    derivative = radius * (-2 * inner + outer) / 3
    potential, force = portal_potential_force(kappa, mass, phi, derivative)
    return {'phi_eV': phi, 'V_eV': potential, 'F_N': force * EV_J / atom.HBARC}


def photon_cross_section(coefficient, mass, photon_ev):
    """Unpolarized 2 -> 2 for L_eff = C |psi|^2 F^2/4, psi initially at rest."""
    s = mass * (mass + 2 * photon_ev)
    momentum = mass * photon_ev / math.sqrt(s)
    return coefficient ** 2 * momentum ** 4 * atom.HBARC ** 2 / (12 * math.pi * s)


def field_integral(z, core, cloud):
    """Parseval integral of E squared for neutral concentric Gaussian charges."""
    mixed = math.hypot(core, cloud) / math.sqrt(2)
    # Rewrite the cancellation for core ~= cloud using dimensionless t.
    t = (cloud - core) / (cloud + core)
    r = math.sqrt(1 + t * t)
    bracket = 2 * t * t * (1 / (1 - t * t) + 1 / (r * (1 + r))) / (0.5 * (core + cloud))
    return z * z * atom.matter.ALPHA * bracket / math.sqrt(math.pi)


def stopping_row(name, kappa, mass, cutoff, phi_mass, speed=1e-3):
    density, molar_mass, charge = MEDIA[name]
    target_mass = molar_mass * ATOMIC_MASS
    reduced = mass / (1 + mass / target_mass)
    incident_p = reduced * speed
    photon_ev = min(0.01 * mass, 0.01 * cutoff, 0.01)
    infrared = max(phi_mass, 2 * incident_p, photon_ev)
    if infrared >= cutoff:
        raise ValueError('matching benchmark requires a hierarchy below the cutoff')
    # Leading logarithm with vanishing finite matching term at the stated cutoff.
    coefficient = kappa * atom.COUPLING ** 2 * math.log(cutoff / infrared) / (16 * math.pi ** 2)
    smear = 10 / cutoff
    core, cloud = math.hypot(atom.SIGMA, smear), math.hypot(atom.BOHR, smear)
    integral = field_integral(charge, core, cloud)
    born0 = -reduced * coefficient * integral / (8 * math.pi * mass)
    sigma = 4 * math.pi * born0 ** 2 * atom.HBARC ** 2
    number = density * 1000 * AVOGADRO / molar_mass
    max_recoil = 2 * incident_p ** 2 / target_mass
    inverse_mfp = number * sigma
    return {'medium': name, 'speed_c': speed, 'C_eV_inv2': coefficient, 'photon_eV': photon_ev,
            'photon_sigma_m2': photon_cross_section(coefficient, mass, photon_ev),
            'matter_sigma_born_upper_m2': sigma, 'inverse_mfp_upper_m_inv': inverse_mfp,
            'mfp_lower_m': 1 / inverse_mfp if inverse_mfp else None,
            'stopping_upper_eV_m': inverse_mfp * max_recoil,
            'isotropic_low_q_stopping_eV_m': inverse_mfp * max_recoil / 2,
            'qmax_times_cloud': 2 * incident_p * cloud, 'born_strength': abs(born0) / cloud,
            'target_m3': number, 'recoil_max_eV': max_recoil, 'smear_m': smear * atom.HBARC,
            'target_spacing_m': number ** (-1 / 3)}
