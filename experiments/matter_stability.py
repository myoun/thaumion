"""Sufficient stability regions for a regulated axion-type candidate.

Run with numpy, scipy and matplotlib:
    python matter_stability.py --output /path/to/output

Certificates apply to classical fields with Gaussian-smeared unit charges.
Binding bounds apply to the static, spin-independent nonrelativistic model.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import erf, erfc, hyp1f1

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ALPHA = 7.2973525643e-3
ELECTRON_MASS_EV = 510998.95069
HBARC_EV_FM = 197326980.4
PROTON_RMS_FM = 0.84075
CHARGE = np.sqrt(4*np.pi*ALPHA)
EXPONENTS = np.array([3.425250914, 0.6239137298, 0.1688554040])
COEFFICIENTS = np.array([0.1543289673, 0.5353281423, 0.4446345422])


def charge_bounds(sigma, count):
    """Analytic envelopes use enclosed(y) <= min(1, sqrt(2/pi)*y^3/3)."""
    envelope = (np.sqrt(2/np.pi)/3)**(1/3)
    radial_field_bound = CHARGE*envelope/(4*np.pi*sigma)
    pointwise_field_bound = count*CHARGE*envelope**2/(4*np.pi*sigma**2)
    return {
        'sigma_in_electron_compton_units': float(sigma),
        'charge_count': count,
        'single_charge_sup_rE_upper_bound': float(radial_field_bound),
        'all_position_E_upper_bound': float(pointwise_field_bound),
        'hardy_gamma_upper_bound': float(1/(2*count*radial_field_bound)),
        'self_energy_per_charge_in_me': float(ALPHA/(2*np.sqrt(np.pi)*sigma)),
    }


def hydrogen_bound(smear):
    """Exponential hydrogen 1s trial and exact point-Coulomb lower bound."""
    integral, error = quad(lambda y: y*np.exp(-4*smear*y)*erfc(y),
                           0, np.inf, epsabs=1e-12, epsrel=1e-12)
    correction = 16*smear**2*integral
    return {'lower_hartree': -0.5, 'trial_upper_hartree': float(-0.5+correction),
            'softening_correction_hartree': float(correction),
            'quadrature_error_estimate_hartree': float(16*smear**2*error)}


def orbital_integrals(centers, exponents, weights, nuclei, smear):
    """Normalized s-Gaussian orbital integrals for erf(r/(2s))/r pairs."""
    p = exponents[:, None]+exponents[None, :]
    reduced = exponents[:, None]*exponents[None, :]/p
    separation = centers[:, None]-centers[None, :]
    product_center = (exponents[:, None]*centers[:, None]
                      + exponents[None, :]*centers[None, :])/p
    norms = (2*exponents/np.pi)**0.75
    overlap = norms[:, None]*norms[None, :]*(np.pi/p)**1.5*np.exp(-reduced*separation**2)
    weights = weights/np.sqrt(weights@overlap@weights)
    pair_weights = weights[:, None]*weights[None, :]*overlap
    kinetic = reduced*(3-2*reduced*separation**2)
    effective_p = p/(1+4*smear**2*p)
    attraction = np.zeros_like(p)
    for nucleus in nuclei:
        attraction -= 2*np.sqrt(effective_p/np.pi)*hyp1f1(
            0.5, 1.5, -effective_p*(product_center-nucleus)**2)
    one_body = np.sum(pair_weights*(kinetic+attraction))
    p_flat = p.ravel()
    center_flat = product_center.ravel()
    pair_flat = pair_weights.ravel()
    reduced_pair = p_flat[:, None]*p_flat[None, :]/(p_flat[:, None]+p_flat[None, :])
    effective_pair = reduced_pair/(1+4*smear**2*reduced_pair)
    kernel = 2*np.sqrt(effective_pair/np.pi)*hyp1f1(
        0.5, 1.5, -effective_pair*(center_flat[:, None]-center_flat[None, :])**2)
    repulsion = pair_flat@kernel@pair_flat
    return float(one_body), float(repulsion)


def molecule_trial(distance, smear):
    """Two opposite-spin electrons occupy a normalized bonding STO-3G orbital."""
    centers = np.repeat(np.array([-distance/2, distance/2]), 3)
    one_body, repulsion = orbital_integrals(
        centers, np.tile(EXPONENTS, 2), np.tile(COEFFICIENTS, 2),
        (-distance/2, distance/2), smear)
    nuclear = 1/distance if smear == 0 else erf(distance/(2*smear))/distance
    return 2*one_body+repulsion+nuclear


def binding_study(sigma):
    smear = sigma*ALPHA
    hydrogen = hydrogen_bound(smear)
    optimum = minimize_scalar(lambda distance: molecule_trial(distance, smear),
                               bounds=(0.8, 2.5), method='bounded',
                               options={'xatol': 1e-8})
    trial = molecule_trial(float(optimum.x), smear)
    ionization_trial = molecule_trial(1.0, smear)
    ionization_lower = -2+erf(1/(2*smear))
    # Each separated softened H atom has E >= -0.5 Ha. A molecular trial
    # below -1 Ha therefore certifies binding against the neutral 2H channel.
    return {'hydrogen': hydrogen,
            'H2_R1_ionization_trial_hartree': float(ionization_trial),
            'H2_R1_ionization_threshold_lower_hartree': float(ionization_lower),
            'H2_R1_ionization_margin_hartree': float(ionization_lower-ionization_trial),
            'H2_trial_R_bohr': float(optimum.x),
            'H2_trial_energy_hartree': float(trial),
            'H2_energy_at_R1p4_hartree': float(molecule_trial(1.4, smear)),
            'neutral_2H_threshold_lower_bound_hartree': -1.0,
            'H2_binding_margin_against_2H_hartree': float(-1-trial),
            'H2_binding_margin_against_2H_eV': float((-1-trial)*ALPHA**2*ELECTRON_MASS_EV)}


def verify_integrals():
    exponent = 0.3
    one_body, repulsion = orbital_integrals(
        np.array([0.0]), np.array([exponent]), np.array([1.0]), (0.0,), 0.0)
    np.testing.assert_allclose(one_body, 1.5*exponent-2*np.sqrt(2*exponent/np.pi), atol=1e-13)
    np.testing.assert_allclose(repulsion, 2*np.sqrt(exponent/np.pi), atol=1e-13)
    point_trial = molecule_trial(1.4, 0.0)
    assert -1.117 < point_trial < -1.116
    assert hydrogen_bound(0.0)['trial_upper_hartree'] == -0.5
    smear = 0.2
    density = lambda r: 4*np.pi*r*r*(2*exponent/np.pi)**1.5*np.exp(-2*exponent*r*r)
    direct_attraction = quad(lambda r: -density(r)*erf(r/(2*smear))/r, 0, np.inf)[0]
    relative_density = lambda r: 4*np.pi*r*r*(exponent/np.pi)**1.5*np.exp(-exponent*r*r)
    direct_repulsion = quad(lambda r: relative_density(r)*erf(r/(2*smear))/r, 0, np.inf)[0]
    one_body, repulsion = orbital_integrals(
        np.array([0.0]), np.array([exponent]), np.array([1.0]), (0.0,), smear)
    np.testing.assert_allclose(one_body, 1.5*exponent+direct_attraction, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(repulsion, direct_repulsion, rtol=1e-11, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    verify_integrals()
    sigma_reference = PROTON_RMS_FM*ELECTRON_MASS_EV/(np.sqrt(3)*HBARC_EV_FM)
    masses = np.geomspace(1e-12, 1e6, 301)
    couplings = np.geomspace(1e-24, 1e-7, 321)
    mass_grid, coupling_grid = np.meshgrid(masses, couplings)
    studies = []
    for factor in (0.5, 1.0, 2.0):
        sigma = factor*sigma_reference
        bounds = charge_bounds(sigma, 4)
        binding = binding_study(sigma)
        assert binding['hydrogen']['trial_upper_hartree'] < 0
        assert binding['H2_binding_margin_against_2H_hartree'] > 0.1
        assert binding['H2_R1_ionization_margin_hartree'] > 0.06
        studies.append({'radius_factor': factor, 'bounds': bounds, 'binding': binding})
    central = studies[1]
    bound = central['bounds']
    hardy_limit = bound['hardy_gamma_upper_bound']/ELECTRON_MASS_EV
    pointwise_limit = mass_grid/(bound['all_position_E_upper_bound']*ELECTRON_MASS_EV**2)
    certified = coupling_grid < hardy_limit
    pointwise_certified = coupling_grid < pointwise_limit
    single_bound = charge_bounds(sigma_reference, 1)
    radial_grid = np.geomspace(1e-5, 1e5, 10000)
    enclosed = erf(radial_grid/np.sqrt(2))-np.sqrt(2/np.pi)*radial_grid*np.exp(-radial_grid**2/2)
    actual_rE = CHARGE/(4*np.pi*sigma_reference)*np.max(enclosed/radial_grid)
    assert actual_rE < single_bound['single_charge_sup_rE_upper_bound']
    table = np.column_stack((mass_grid.ravel(), coupling_grid.ravel(),
                             certified.ravel().astype(int), pointwise_certified.ravel().astype(int)))
    np.savetxt(args.output/'parameter_grid.csv', table, delimiter=',',
               header='mass_eV,g_eV_inverse,hardy_fixed_charge_certificate,old_pointwise_certificate',
               fmt=['%.10e', '%.10e', '%d', '%d'])
    distances = np.linspace(0.6, 5, 150)
    molecular_curve = np.array([molecule_trial(distance, sigma_reference*ALPHA) for distance in distances])
    np.savetxt(args.output/'H2_trial_curve.csv', np.column_stack((distances, molecular_curve)),
               delimiter=',', header='R_bohr,total_trial_energy_hartree')
    example_gamma = 1e-5
    example_mass = 1e-5
    payload = {
        'date_local': '2026-12-03',
        'scope': 'classical fixed-charge field certificate and reduced static nonrelativistic binding; full quantum axion-QED and bulk phases remain open',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
        'constants': {'alpha': ALPHA, 'electron_mass_eV': ELECTRON_MASS_EV,
                      'proton_rms_fm': PROTON_RMS_FM, 'hbarc_eV_fm': HBARC_EV_FM},
        'regularization': 'all elementary charges, including the electron, have Gaussian width sigma; this is a model cutoff assumption',
        'mass_range_eV': [float(masses[0]), float(masses[-1])],
        'coupling_range_eV_inverse': [float(couplings[0]), float(couplings[-1])],
        'grid_size': int(certified.size),
        'certified_grid_points': int(np.count_nonzero(certified)),
        'old_pointwise_certified_grid_points': int(np.count_nonzero(pointwise_certified)),
        'radius_studies': studies,
        'H2_hardy_limit_g_eV_inverse': float(hardy_limit),
        'example': {'mass_eV': example_mass, 'g_me': example_gamma,
                    'g_eV_inverse': float(example_gamma/ELECTRON_MASS_EV),
                    'hardy_gradient_margin': float(1-(example_gamma/bound['hardy_gamma_upper_bound'])**2),
                    'g_times_inverse_sigma': float(example_gamma/sigma_reference)},
        'sources': ['https://physics.nist.gov/cuu/pdf/all.pdf',
                    'https://www.basissetexchange.org/basis/sto-3g/format/nwchem/?elements=1&version=1',
                    'https://journals.aps.org/prd/abstract/10.1103/PhysRevD.98.115008'],
        'scientific_checks_passed': True,
    }
    (args.output/'results.json').write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].pcolormesh(masses, couplings, certified.astype(int), shading='nearest',
                       cmap=matplotlib.colors.ListedColormap(['#f0f0f0', '#b1d7cb']), vmin=0, vmax=1)
    axes[0].plot(masses, masses/(bound['all_position_E_upper_bound']*ELECTRON_MASS_EV**2),
                 '--', color='#b16426', label='Earlier pointwise sufficient bound')
    for study in studies:
        limit = study['bounds']['hardy_gamma_upper_bound']/ELECTRON_MASS_EV
        axes[0].axhline(limit, linewidth=1, label=f"Hardy bound, radius x{study['radius_factor']}")
    axes[0].scatter([example_mass], [example_gamma/ELECTRON_MASS_EV], color='black', zorder=5)
    axes[0].set(xscale='log', yscale='log', ylim=(couplings[0], couplings[-1]),
                xlabel='Thaumic mass m [eV]', ylabel='Coupling |g| [1/eV]',
                title='Green: sufficient fixed-charge field certificate, N=4')
    axes[0].legend(fontsize=7, loc='lower right')
    axes[1].plot(distances, molecular_curve, label='H2 variational upper bound')
    axes[1].axhline(-1, linestyle='--', color='black', label='Lower bound of separated 2H threshold')
    axes[1].scatter([central['binding']['H2_trial_R_bohr']],
                     [central['binding']['H2_trial_energy_hartree']], color='#b16426')
    axes[1].set(xlabel='Internuclear distance [Bohr radii]', ylabel='Energy [Hartree]',
                title='Binding against the neutral dissociation channel')
    axes[1].legend(fontsize=8)
    figure.savefig(args.output/'matter_stability.png', dpi=170)
    plt.close(figure)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
