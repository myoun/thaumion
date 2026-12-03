"""Build Task 6 CSV, JSON, and figures from the worktree's reference data."""

import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import warnings

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import scipy
from scipy.integrate import quad

from experiments.task6 import atomic_molecular_recheck as atom
from experiments.task6 import constraints_and_optics as optics
from experiments.task6 import matter_mana_forces as forces

RESULTS = ROOT / 'results/task6'
FIGURES = ROOT / 'results/figures/task6'
INPUTS = ('matter-stability-region.json', 'conversion-scales.json', 'task1/summary.json', 'task2/summary.json')


def encode_summary(summary):
    """Serialize result scalars while rejecting non-finite measurements."""
    def scalar_to_builtin(value):
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')

    return json.dumps(summary, default=scalar_to_builtin, allow_nan=False, indent=2)


def load_reference(name):
    return json.loads((ROOT / 'results' / name).read_text(encoding='utf-8'))


def write_csv(name, rows):
    keys = dict.fromkeys(key for row in rows for key in row)
    with (RESULTS / name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def baseline_checks(bounds, binding, matter, conversion, task2):
    hardy_err = abs(bounds['hardy_gamma_upper_bound'] - matter['analytic_certificate']['g_me_upper_bound'])
    bind_err = abs(binding['H2_binding_margin_against_2H_eV'] - matter['H2']['neutral_dissociation_margin_lower_eV'])
    hydrogen_err = abs(binding['hydrogen']['trial_upper_hartree'] - matter['hydrogen']['trial_upper_hartree'])
    field_err = 0.0
    for label, saved in conversion['material_estimates_in_B'].items():
        field = float(label.removesuffix('_T'))
        row = atom.evaluate(0.0, field, bounds, binding)
        field_err = max(field_err,
                        abs(row['H2_legacy_leading_margin_eV'] - saved['H2_neutral_margin_lower_eV']),
                        abs(row['H2_legacy_leading_ionization_eV'] - saved['H2_R1_ionization_margin_lower_eV']),
                        abs(row['pair_leading_upper_eV'] - saved['pair_shift_upper_eV']))
    params = task2['baseline_parameters']
    threshold = task2['mana_background_summary']['plasma_vs_mana_restoration']['delta_m2_90pct_analytic_ev2']
    omega, length, g = params['omega_benchmark_eV'], params['L_ref_m'], params['g_eV_inv']
    p_vac, _ = optics.vacuum_conversion(g, 10, omega, length, atom.MASS ** 2)
    saved_vac = task2['six_media_benchmark_2eV_10T'][0]['T_gamma_phi']
    analytical_threshold = 2 * omega * abs(g) * atom.TESLA_EV2 * 10 / 3 - atom.MASS ** 2
    return {'Hardy_abs': hardy_err, 'H2_zero_T_eV': bind_err, 'H_1s_Hartree': hydrogen_err,
            'conversion_static_max_abs_eV': field_err, 'task2_vacuum_abs_probability': abs(p_vac - saved_vac),
            'task2_blocking_threshold_abs_eV2': abs(analytical_threshold - threshold)}


def numerical_checks():
    strength = 10 * atom.TESLA_EV2 * abs(atom.COUPLING)
    mass = atom.MASS

    def integral_kernel(x):
        ratio = strength / math.sqrt(mass * mass + (mass * x) ** 2)
        u = ratio * ratio
        average = u * (1 / 3 - u / 5 + u * u / 7 - u ** 3 / 9)
        return math.exp(-(atom.SIGMA * mass * x) ** 2) * average

    direct = 2 * atom.matter.ALPHA * mass / math.pi * quad(integral_kernel, 0, np.inf, epsabs=1e-13)[0]
    pair = atom.pair_shift(strength, mass)[0]
    classical = forces.hydrogen_dipole(1e-8, 1, 10, True, 24)
    tail = forces.hydrogen_dipole(1e-8, 1, 10, True, 12)
    sphere = forces.field_integral(10, 1, 5)
    sphere_num = 100 * atom.matter.ALPHA * quad(
        lambda r: (forces.enclosed_charge(r) - forces.enclosed_charge(r / 5)) ** 2 / r ** 2,
        0, np.inf, epsabs=1e-12)[0]
    q, x = 1e-4, 4000.0
    props = (1e-8, 1.0, atom.MASS ** 2, 0.65, 1950, q)
    check = forces.classical_mode(*props, x)
    v0 = forces.classical_mode(*props, x - 0.5)['V_eV']
    v1 = forces.classical_mode(*props, x + 0.5)['V_eV']
    force_numerical = (v0 - v1) * forces.EV_J / atom.HBARC
    return {'pair_kernel_relative_error': abs(direct / pair - 1),
            'hydrogen_dipole_tail_relative_change': abs(tail['F_N'] / classical['F_N'] - 1),
            'gaussian_field_integral_relative_error': abs(sphere_num / sphere - 1),
            'classical_force_finite_difference_relative_error': abs(force_numerical / check['F_N'] - 1)}


def save_figure(fig, filename):
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message=r'Glyph .* missing from.*')
            fig.tight_layout()
            fig.canvas.draw()
            labels = sorted({entry.get_text() for entry in fig.findobj(Text) if entry.get_text()})
            if not all(label.isascii() for label in labels):
                raise ValueError(f'Non-ASCII figure labels: {labels}')
            fig.savefig(FIGURES / filename, dpi=160, metadata={'Description': ' | '.join(labels)})
    finally:
        plt.close(fig)


def plot_results(atomic, scatter, optical, bounds):
    files = ['atomic_recheck.png', 'scattering_benchmark.png', 'optical_envelopes.png', 'constraint_layers.png']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    rows = sorted((row for row in atomic if row['B_T'] == 100 and row['mass_sq_eV2'] > 0),
                  key=lambda row: row['mass_eV'])
    masses = [row['mass_eV'] for row in rows]
    axes[0].loglog(masses, [row['pair_exact_upper_eV'] for row in rows], label='Exact static bound')
    axes[0].loglog(masses, [row['pair_leading_upper_eV'] for row in rows], '--', label='Leading bound')
    axes[0].set(xlabel='Effective scalar mass (eV)', ylabel='Pair energy bound (eV)')
    axes[0].legend()
    axes[1].semilogx(masses, [row['H2_neutral_margin_lower_eV'] for row in rows], 'o-')
    axes[1].set(xlabel='Effective scalar mass (eV)', ylabel='H2 dissociation margin at 100 T (eV)')
    axes[1].ticklabel_format(axis='y', style='plain', useOffset=False)
    save_figure(fig, files[0])

    fig, ax = plt.subplots(figsize=(7, 4))
    for label in 'ABCD':
        rows = [row for row in scatter if row['set'] == label and row['speed_c'] == 1e-3]
        ax.semilogy([row['medium'] for row in rows], [row['stopping_upper_eV_m'] for row in rows], 'o-', label='Set ' + label)
    ax.set(ylabel='Independent-target Born bound (eV/m)', xlabel='Illustrative material')
    ax.legend()
    save_figure(fig, files[1])

    fig, ax = plt.subplots(figsize=(7, 4))
    for label in 'ABCD':
        rows = [row for row in optical if row['set'] == label and row['B_T'] == 10 and not row['ordinary_opaque_for_path']]
        ax.semilogy([row['medium'] for row in rows], [abs(row['phase_rad']) for row in rows], 'o-', label='Set ' + label)
    ax.axhline(optics.PHASE_FLOOR, color='black', linestyle=':', label='Illustrative phase sensitivity')
    ax.set(ylabel='Absolute bulk eigenmode phase shift (rad)', xlabel='Medium at 2 eV, 10 T over 1 m')
    ax.legend()
    save_figure(fig, files[2])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].axhline(bounds['hardy_gamma_upper_bound'] * 1e9 / atom.matter.ELECTRON_MASS_EV, label='Hardy sufficient ceiling')
    axes[0].axhline(abs(atom.COUPLING) * 1e9, linestyle=':', label='Model A benchmark')
    axes[0].set(xlim=(1e-8, 1), xscale='log', yscale='log', xlabel='Vacuum mass (eV)', ylabel='Coupling (1/GeV)', title='Fictional matter certificate')
    axes[0].legend()
    cast = optics.REAL['CAST']
    axes[1].loglog([1e-8, cast['mass_upper_eV']], [cast['g_GeV_inv']] * 2, label='CAST plateau (95% CL)')
    axes[1].plot([atom.MASS], [abs(atom.COUPLING) * 1e9], 'o', label='Model A benchmark')
    axes[1].set(xlim=(1e-8, 1), xlabel='Vacuum mass (eV)', ylabel='Coupling (1/GeV)', title='Real-world comparison')
    axes[1].legend()
    save_figure(fig, files[3])
    return files


def main():
    matter, conversion, task1, task2 = [load_reference(name) for name in INPUTS]
    bounds, binding = atom.zero_field_baseline()
    sets = [optics.set_constraints(item) for item in task1['r1_1_parameter_scan']['representative_sets']]
    shifts = [(-1.01 * atom.MASS ** 2), -atom.MASS ** 2,
              *((ratio - 1) * atom.MASS ** 2 for ratio in (1e-12, 1e-8, 1e-5, 1e-3, 0.1)),
              0.0, *(entry['delta_m2_eV2'] for entry in sets)]
    atomic = [atom.evaluate(shift, b, bounds, binding) for shift in shifts for b in (0, *optics.FIELDS_T, 100)]
    optical, scatter, classical = [], [], []
    media = task2['six_media_benchmark_2eV_10T'][:6]
    omega = task2['baseline_parameters']['omega_benchmark_eV']
    for entry in sets:
        symbol, kappa, mass, cutoff, delta = (entry[key] for key in ('set', 'kappa', 'M_eV', 'Lambda_eV', 'delta_m2_eV2'))
        for field in optics.FIELDS_T:
            for medium in media:
                optical.append(dict(optics.optics_row(medium, delta, atom.COUPLING, field, omega),
                                    set=symbol, probe_omega_over_mana_cutoff=omega / cutoff))
            q = 2 * math.pi * atom.HBARC / 0.1
            e = 1e6 * atom.TESLA_EV2 / atom.LIGHT_SPEED
            macro = forces.classical_mode(kappa, mass, atom.MASS ** 2 + delta, e, field * atom.TESLA_EV2, q, math.pi / (4 * q))
            classical.append(dict(macro, set=symbol, scenario='sinusoidal_1MV_per_m_period_10cm', B_T=field,
                                  q_over_cutoff=q / cutoff))
        for field, intrinsic in [(0, True), (10, False), (10, True)]:
            row = forces.hydrogen_dipole(kappa, mass, field, intrinsic)
            classical.append(dict(row, set=symbol, scenario='hydrogen_axis_r_equal_bohr', B_T=field,
                                  intrinsic_dipole=intrinsic, q_over_cutoff=1 / (atom.BOHR * cutoff),
                                  mass_times_bohr=math.sqrt(atom.MASS ** 2 + delta) * atom.BOHR))
        for speed in (1e-5, 1e-4, 1e-3):
            for name in forces.MEDIA:
                scatter.append(dict(forces.stopping_row(name, kappa, mass, cutoff, atom.MASS, speed), set=symbol))
    grid = [optics.theoretical_row(m, g, delta, bounds['hardy_gamma_upper_bound'], omega, 1)
            for m in np.geomspace(1e-8, 1, 25) for g in np.geomspace(1e-22, 1e-7, 31)
            for delta in (0.0, 7.5e-9, -1e-10)]
    baseline = baseline_checks(bounds, binding, matter, conversion, task2)
    convergence = numerical_checks()
    if (max(baseline.values()) > 1e-9 or max(convergence.values()) > 1e-5
            or max(entry['cs2_error'] for entry in sets) > 1e-12
            or max(entry['shift_error_eV2'] for entry in sets) > 1e-12):
        raise RuntimeError(f'Verification failed: {baseline}, {convergence}, {sets}')
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fictional_sets = [{key: value for key, value in entry.items() if key != 'tree_DM_sigma_over_mass_cm2_g'}
                      for entry in sets]
    mana_grid = [optics.mana_constraint_slice(m, lam, ratio * m, kappa, 1.0)
                 for m in np.geomspace(1e-4, 1e3, 12) for lam in np.geomspace(1e-3, 1, 14)
                 for ratio in (2, 10, 30, 100) for kappa in (-1e-6, 0.0, 1e-6, 1e-3)]
    tables = {'atomic_recheck.csv': atomic, 'classical_forces.csv': classical, 'scattering.csv': scatter,
              'optics.csv': optical, 'fictional_constraints.csv': grid,
              'mana_sets.csv': fictional_sets, 'fictional_mana_constraints.csv': mana_grid}
    for name, rows in tables.items():
        write_csv(name, rows)
    figures = plot_results(atomic, scatter, optical, bounds)
    versions = {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                'matplotlib': matplotlib.__version__, 'backend': matplotlib.get_backend(), 'platform': platform.platform()}
    summary = {'task': 'Task 6: Standard physics compatibility', 'environment': versions,
               'input_sha256': {name: hashlib.sha256((ROOT / 'results' / name).read_bytes()).hexdigest() for name in INPUTS},
               'verification': {'baseline': baseline, 'convergence': convergence, 'png_glyph_warnings': 0},
               'fictional_matter_constraints': {'Hardy_abs_g_me_upper': bounds['hardy_gamma_upper_bound'],
                                               'mana_sets': fictional_sets},
               'real_world_comparisons': {'references': optics.REAL, 'benchmark_abs_g_GeV_inv': abs(atom.COUPLING) * 1e9,
                                          'benchmark_to_CAST_ratio': abs(atom.COUPLING) * 1e9 / optics.REAL['CAST']['g_GeV_inv'],
                                          'conditional_tree_DM_sigma_over_mass_cm2_g': {entry['set']: entry['tree_DM_sigma_over_mass_cm2_g'] for entry in sets}},
               'task2_reused': {'benchmark': {row['key']: row['T_gamma_phi'] for row in media},
                                'vacuum_baseline': task2['vacuum_baseline_check'],
                                'conservation': task2['conservation_verification'],
                                'resonance': task2['plasma_resonance_benchmark'],
                                'background': task2['mana_background_summary']},
               'diagnostics': {'phase_floor_rad': optics.PHASE_FLOOR, 'conversion_floor': optics.FRACTION_FLOOR,
                               'max_scattering_born_stopping_eV_m': max(row['stopping_upper_eV_m'] for row in scatter),
                               'optics_air_10T': [row for row in optical if row['medium'] == 'air' and row['B_T'] == 10],
                               'atomic_100T_zero_shift': atom.evaluate(0, 100, bounds, binding)},
               'csv_rows': {name: len(rows) for name, rows in tables.items()}, 'png_files': figures}
    (RESULTS / 'summary.json').write_text(encode_summary(summary) + '\n', encoding='utf-8')
    (RESULTS / 'environment.txt').write_text(''.join(f'{key}={value}\n' for key, value in versions.items()), encoding='utf-8')
    print('Task 6 generated 7 CSV files, 4 PNGs, summary.json and environment.txt.')
    print('Baseline absolute errors:', json.dumps(baseline, sort_keys=True))
    print('Convergence relative errors:', json.dumps(convergence, sort_keys=True))
    print('PNG glyph warnings: 0')


if __name__ == '__main__':
    main()
