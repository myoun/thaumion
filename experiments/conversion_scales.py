"""Vacuum magnetic-slab conversion scales for a provisional Thaumion model.

Run: python conversion_scales.py --output /path/to/output
The relativistic, coherent two-state approximation excludes absorption and plasma.
Matter estimates extend the previous regulated, fixed-nuclei static model.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

import matter_stability as matter

matplotlib.use('Agg')
import matplotlib.pyplot as plt

MASS_EV = 1e-5
COUPLING = 1e-5/matter.ELECTRON_MASS_EV
BEAM_ENERGY_EV = 2.0
HBARC = matter.HBARC_EV_FM*1e-15
LIGHT_SPEED = 299792458.0
EV_JOULE = 1.602176634e-19
MU_ZERO = 1.25663706127e-6
BOHR_MAGNETON = 5.7883817982e-5
TESLA_EV_SQUARED = 2*matter.ELECTRON_MASS_EV*BOHR_MAGNETON/matter.CHARGE
HARTREE_EV = matter.ALPHA**2*matter.ELECTRON_MASS_EV
ATOMIC_MAGNETIC_TESLA = HARTREE_EV/(2*BOHR_MAGNETON)
DENSITY_EV4_TO_SI = EV_JOULE/HBARC**3


def mixing(field, mass=MASS_EV, coupling=COUPLING):
    strength = coupling*TESLA_EV_SQUARED*np.asarray(field)
    mismatch = mass*mass/(2*BEAM_ENERGY_EV)
    wavenumber = np.sqrt(strength**2+mismatch**2)
    maximum = np.divide(strength**2, wavenumber**2,
                        out=np.zeros_like(wavenumber), where=wavenumber > 0)
    return strength, mismatch, wavenumber, maximum


def probability(field, length, mass=MASS_EV, coupling=COUPLING):
    strength, mismatch, wavenumber, maximum = mixing(field, mass, coupling)
    return maximum*np.sin(wavenumber*np.asarray(length)/(2*HBARC))**2


def first_length(field, target, mass=MASS_EV, coupling=COUPLING):
    strength, mismatch, wavenumber, maximum = mixing(field, mass, coupling)
    if maximum < target or wavenumber == 0:
        return None
    return float(2*HBARC*np.arcsin(np.sqrt(np.clip(target/maximum, 0, 1)))/wavenumber)


def electrostatic_pair_shift(field):
    """Uniform bound on the leading static pair-potential correction, in eV."""
    strength = float(mixing(field)[0])
    ratio = strength/MASS_EV
    sigma_eV_inverse = matter.PROTON_RMS_FM/(np.sqrt(3)*HBARC*1e15)
    def integrand(angle):
        local_ratio = ratio*np.cos(angle)
        square = local_ratio**2
        if square < 1e-4:
            defect_over_square = 1/3-square/5+square**2/7-square**3/9
        else:
            defect_over_square = (1-np.arctan(local_ratio)/local_ratio)/square
        cutoff = np.exp(-(sigma_eV_inverse*MASS_EV*np.tan(angle))**2)
        return defect_over_square*cutoff
    integral, error = quad(integrand, 0, np.pi/2, epsabs=1e-12, epsrel=1e-11)
    calculated = 2*matter.ALPHA*MASS_EV*ratio**2*integral/np.pi
    upper = matter.ALPHA*strength**2/(3*MASS_EV)
    assert calculated <= upper*(1+1e-10)
    return float(calculated), float(upper)


def material_estimate(field, binding):
    pair_calculated, pair_upper = electrostatic_pair_shift(field)
    # Positive Gaussian bonding weights give <r_perp^2> <= 1/(2*a_min)
    # for a molecular axis parallel to the background magnetic field.
    moment_bound = 1/(2*np.min(matter.EXPONENTS))
    diamagnetic_upper = 2*(field/ATOMIC_MAGNETIC_TESLA)**2*moment_bound*HARTREE_EV/8
    zeeman_allowance = 2*BOHR_MAGNETON*field
    neutral_margin = binding['H2_binding_margin_against_2H_eV']-zeeman_allowance-diamagnetic_upper-8*pair_upper
    ionization_margin = binding['H2_R1_ionization_margin_hartree']*HARTREE_EV-zeeman_allowance-diamagnetic_upper-9*pair_upper
    return {'B_tesla': field, 'gB_over_m': float(mixing(field)[0]/MASS_EV),
            'pair_shift_calculated_eV': pair_calculated,
            'pair_shift_upper_eV': pair_upper,
            'diamagnetic_trial_upper_eV': float(diamagnetic_upper),
            'electron_zeeman_allowance_eV': float(zeeman_allowance),
            'H2_neutral_margin_lower_eV_in_approximation': float(neutral_margin),
            'H2_R1_ionization_margin_lower_eV_in_approximation': float(ionization_margin)}


def verify_propagation():
    norm_errors = []
    conversion_errors = []
    for field in (0.01, 1.0, 10.0, 100.0):
        length = first_length(field, 0.5)
        strength, mismatch, wavenumber, maximum = mixing(field)
        hamiltonian = np.array([[0, strength/2], [strength/2, -mismatch]])/HBARC
        for initial in (np.array([1+0j, 0j]), np.array([0j, 1+0j])):
            solved = solve_ivp(lambda position, state: -1j*hamiltonian@state,
                               (0, length), initial, method='DOP853', rtol=1e-11, atol=1e-13)
            final = solved.y[:, -1]
            norm_errors.append(abs(np.vdot(final, final).real-1))
            converted_index = 1 if initial[0] else 0
            conversion_errors.append(abs(abs(final[converted_index])**2-probability(field, length)))
    np.testing.assert_allclose(DENSITY_EV4_TO_SI*TESLA_EV_SQUARED**2, 1/MU_ZERO, rtol=1e-8)
    np.testing.assert_allclose(probability(10, 1, mass=0),
                               np.sin(COUPLING*10*TESLA_EV_SQUARED/(2*HBARC))**2, atol=1e-15)
    assert probability(10, 10, coupling=0) == 0
    assert max(norm_errors) < 1e-9
    assert max(conversion_errors) < 1e-9
    return {'max_probability_error_vs_ODE': float(max(conversion_errors)),
            'max_ODE_norm_error': float(max(norm_errors))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checks = verify_propagation()
    sigma = matter.PROTON_RMS_FM*matter.ELECTRON_MASS_EV/(np.sqrt(3)*matter.HBARC_EV_FM)
    bounds = matter.charge_bounds(sigma, 4)
    binding = matter.binding_study(sigma)
    rows = []
    for field in (0.00005, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        row = {'B_tesla': field, 'max_conversion_fraction': float(mixing(field)[3])}
        for target in (0.1, 0.5, 0.9):
            length = first_length(field, target)
            row[f'L_{int(target*100)}_meters'] = length
            row[f't_{int(target*100)}_seconds'] = None if length is None else length/LIGHT_SPEED
        rows.append(row)
    finite_lengths = []
    for length in (1.0, 10.0, 100.0):
        mismatch = MASS_EV**2/(2*BEAM_ENERGY_EV)
        first_peak_strength = np.sqrt((np.pi*HBARC/length)**2-mismatch**2)
        first_peak_field = first_peak_strength/(COUPLING*TESLA_EV_SQUARED)
        for target in (0.1, 0.5, 0.9):
            required = brentq(lambda field: probability(field, length)-target,
                              0, first_peak_field, xtol=1e-13)
            finite_lengths.append({'length_m': length, 'target': target, 'minimum_B_tesla_first_branch': required})
    source_stage = 0.5
    output_stage = 0.5
    output_energy = 1.0
    area = 1e-4
    duration = 1e-7
    scalar_energy = output_energy/output_stage
    pump_energy = scalar_energy/source_stage
    velocity = np.sqrt(1-(MASS_EV/BEAM_ENERGY_EV)**2)
    pulse_length = LIGHT_SPEED*velocity*duration
    amplitude = np.sqrt(2*scalar_energy/(area*pulse_length*DENSITY_EV4_TO_SI))/BEAM_ENERGY_EV
    converter_length = first_length(10.0, output_stage)
    magnetic_energy = 10.0**2*area*converter_length/(2*MU_ZERO)
    budget = {'target_output_J': output_energy, 'source_conversion': source_stage,
              'output_conversion': output_stage, 'polarized_photon_input_J': pump_energy,
              'thaumic_pulse_J': scalar_energy, 'area_m2': area, 'pulse_duration_s': duration,
              'pulse_length_m': float(pulse_length), 'scalar_amplitude_eV': float(amplitude),
              'g_times_scalar_amplitude': float(COUPLING*amplitude),
              'converter_B_tesla': 10.0, 'each_converter_length_m': converter_length,
              'two_converter_flight_time_s': 2*converter_length/LIGHT_SPEED,
              'magnetic_energy_in_each_beam_bore_J': magnetic_energy,
              'photon_input_power_W': pump_energy/duration}
    materials = [material_estimate(field, binding) for field in (1.0, 10.0, 100.0)]
    assert all(item['H2_neutral_margin_lower_eV_in_approximation'] > 3 for item in materials)
    assert COUPLING*matter.ELECTRON_MASS_EV < bounds['hardy_gamma_upper_bound']
    sensitivity = [{'mass_eV': mass, 'B_tesla': 10.0,
                    'max_conversion': float(mixing(10, mass=mass)[3]),
                    'L50_m': first_length(10, 0.5, mass=mass)}
                   for mass in (1e-6, 1e-5, 1e-4, 1e-3)]
    coupling_sensitivity = [{'g_factor': factor, 'L50_m_at_10T': first_length(10, 0.5, coupling=COUPLING*factor)}
                            for factor in (0.1, 1.0, 10.0)]
    result = {'date_local': '2026-12-03',
              'model': {'mass_eV': MASS_EV, 'g_eV_inverse': COUPLING,
                        'beam_energy_eV': BEAM_ENERGY_EV, 'photon_wavelength_nm': 2*np.pi*HBARC/BEAM_ENERGY_EV*1e9},
              'assumptions': ['vacuum', 'uniform transverse B', 'single coupled polarization',
                              'coherent relativistic two-state propagation', 'ideal lossless beam',
                              'regulated fixed-nuclei static matter with leading magnetic corrections'],
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'matter_script_sha256': hashlib.sha256(Path(matter.__file__).read_bytes()).hexdigest(),
              'tesla_in_eV_squared': float(TESLA_EV_SQUARED),
              'length_table': rows, 'finite_length_B_thresholds': finite_lengths,
              'pulse_budget': budget, 'material_estimates': materials,
              'mass_sensitivity': sensitivity, 'coupling_sensitivity': coupling_sensitivity,
              'verification': checks}
    (args.output/'results.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    fields = np.geomspace(0.001, 100, 300)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for target in (0.1, 0.5, 0.9):
        lengths = [first_length(field, target) for field in fields]
        axes[0].loglog(fields, [np.nan if length is None else length for length in lengths], label=f'{target:.0%} transfer')
    axes[0].set(xlabel='Transverse magnetic field [T]', ylabel='First conversion length [m]',
                title='2 eV beam at the selected stable-region example')
    axes[0].legend()
    material_fields = np.geomspace(0.1, 100, 100)
    margins = [material_estimate(field, binding)['H2_neutral_margin_lower_eV_in_approximation'] for field in material_fields]
    axes[1].semilogx(material_fields, margins)
    axes[1].axhline(0, color='black', linestyle='--')
    axes[1].set(xlabel='Magnetic field [T]', ylabel='Conservative binding margin [eV]',
                title='H2 neutral dissociation: leading static estimate', ylim=(0, 3.5))
    figure.savefig(args.output/'conversion_scales.png', dpi=170)
    plt.close(figure)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
