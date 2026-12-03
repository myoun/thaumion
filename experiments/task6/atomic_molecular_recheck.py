"""Fixed-charge stability and static magnetic corrections in natural units."""

import math

from scipy.integrate import quad
from scipy.special import erfcx

from experiments import matter_stability as matter

MASS = 1e-5
COUPLING = 1e-5 / matter.ELECTRON_MASS_EV
HBARC = matter.HBARC_EV_FM * 1e-15
LIGHT_SPEED = 299792458.0
MU_ZERO = 1.25663706127e-6
BOHR_MAGNETON = 5.7883817982e-5
TESLA_EV2 = 2 * matter.ELECTRON_MASS_EV * BOHR_MAGNETON / matter.CHARGE
HARTREE = matter.ALPHA ** 2 * matter.ELECTRON_MASS_EV
ATOMIC_B = HARTREE / (2 * BOHR_MAGNETON)
BOHR = 1 / (matter.ALPHA * matter.ELECTRON_MASS_EV)
SIGMA = matter.PROTON_RMS_FM / (math.sqrt(3) * matter.HBARC_EV_FM)
LAMB_EV = 1.05784e9 * 4.135667696e-15


def zero_field_baseline():
    """Re-evaluate the regulated variational and Hardy inputs once per run."""
    sigma_me = SIGMA * matter.ELECTRON_MASS_EV
    return matter.charge_bounds(sigma_me, 4), matter.binding_study(sigma_me)


def uniform_e_instability(mass_sq, strength):
    """Return the unstable band and peak growth for wavevector normal to E."""
    if mass_sq <= 0:
        raise ValueError('strictly positive scalar mass squared required')
    strength = abs(strength)
    if strength ** 2 <= mass_sq:
        return 0.0, 0.0
    return math.sqrt(strength ** 2 - mass_sq), (strength ** 2 - mass_sq) / (2 * strength)


def pair_shift(strength, mass):
    """Uniform pair bound from exact static B kernel and the charge smearing."""
    if mass < 0:
        raise ValueError('nonnegative mass required')
    strength = abs(strength)
    if not strength:
        return 0.0, 0.0

    def integrand(u):
        transverse = strength * u
        scale = math.hypot(mass, transverse)
        return transverse ** 2 * erfcx(SIGMA * scale) / scale if scale else 0.0

    integral = quad(integrand, 0, 1, epsabs=1e-32, epsrel=1e-10)[0]
    leading = matter.ALPHA * strength ** 2 / (3 * mass) if mass else None
    return matter.ALPHA * integral, leading


def evaluate(delta, field_t, bounds, binding):
    mass_sq = MASS ** 2 + delta
    field = abs(field_t)
    strength = abs(COUPLING) * TESLA_EV2 * field
    row = {'delta_m2_eV2': delta, 'B_T': field, 'mass_sq_eV2': mass_sq,
           'status': 'stable_mass' if mass_sq > 0 else 'marginal' if mass_sq == 0 else 'tachyonic',
           'vacuum_growth_eV': math.sqrt(max(0, -mass_sq)),
           'B_energy_J_m3': field ** 2 / (2 * MU_ZERO)}
    if mass_sq <= 0:
        return row
    mass = math.sqrt(mass_sq)
    pair, leading = pair_shift(strength, mass)
    zeeman = BOHR_MAGNETON * field
    diam_scale = (field / ATOMIC_B) ** 2 * HARTREE / 8
    diam_h2 = diam_scale / float(min(matter.EXPONENTS))
    margin_h2 = binding['H2_binding_margin_against_2H_eV'] - 2 * zeeman - diam_h2
    ion_margin = binding['H2_R1_ionization_margin_hartree'] * HARTREE - 2 * zeeman - diam_h2
    wave_band, wave_growth = uniform_e_instability(mass_sq, abs(COUPLING) * TESLA_EV2 * 1e6 / LIGHT_SPEED)
    row.update(
        mass_eV=mass,
        hardy_g_me_upper=bounds['hardy_gamma_upper_bound'],
        hardy_pass=abs(COUPLING) * matter.ELECTRON_MASS_EV < bounds['hardy_gamma_upper_bound'],
        uniform_E_crit_V_m=mass * LIGHT_SPEED / (abs(COUPLING) * TESLA_EV2),
        uniform_E_1MV_m_kmax_eV=wave_band, uniform_E_1MV_m_growth_eV=wave_growth,
        gB_over_m=strength / mass, pair_exact_upper_eV=pair, pair_leading_upper_eV=leading,
        H_trial_margin_lower_eV=-binding['hydrogen']['trial_upper_hartree'] * HARTREE - 2 * diam_scale - pair,
        H2_neutral_margin_lower_eV=margin_h2 - 8 * pair,
        H2_ionization_margin_lower_eV=ion_margin - 9 * pair,
        H2_legacy_leading_margin_eV=margin_h2 - 8 * leading,
        H2_legacy_leading_ionization_eV=ion_margin - 9 * leading,
        H_1s_diamagnetic_eV=2 * diam_scale, electron_Zeeman_eV=zeeman,
        H_pair_transition_bound_eV=2 * pair, H_pair_transition_over_Lamb=2 * pair / LAMB_EV,
        H_pair_transition_over_Zeeman=2 * pair / zeeman if zeeman else None,
    )
    return row
