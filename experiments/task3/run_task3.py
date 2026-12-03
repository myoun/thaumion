"""Reproduce Task 3 from the repository root with the research Python environment."""

import csv
import json
import math
from pathlib import Path
import platform
import sys
import warnings

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.linalg import eigh_tridiagonal

from experiments.task3.cavity import (
    HBARC_EV_M, HBAR_EV_S, MASS_PHI_EV, SETS, eos, fixed_volume_energy_change,
    interface, leakage, outgoing_mode, quadrupole_energy_change, shape_factor, shell,
    step_modes,
)
from experiments.task3.conversion import magnetic_slab, reciprocal_cycle
from experiments.task3.dynamics import (
    difference_drive, floquet, pair_rate, radial_bvp, radial_evolution, smooth_wall_leakage,
)

RESULTS = ROOT/'results/task3'
FIGURES = ROOT/'results/figures/task3'


def save_csv(name, rows):
    with (RESULTS/name).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def spectral_check():
    k = step_modes(10., 1.)[0]
    errors = []
    for count in (200, 400, 800):
        h = 20/count
        x = (np.arange(count)+.5)*h
        main = 2/h**2 + (x > 10.)
        main[[0, -1]] += 1/h**2
        eigenvalue = eigh_tridiagonal(main, np.full(count-1, -1/h**2), eigvals_only=True,
                                      select='i', select_range=(0, 0))[0]
        errors.append(abs(math.sqrt(eigenvalue)/k-1))
    return errors


def cavity_scan():
    rows = []
    for name, params in SETS.items():
        delta_sat = params.kappa*params.rho_sat_ev2
        ell_wall, _ = interface(params)
        threshold = np.pi/2/math.sqrt(delta_sat)
        for ratio in (1.05, 2., 6., 20., 60., 200., 1000.):
            radius = max(ratio*threshold, 8*ell_wall)
            k = step_modes(radius, delta_sat)[0]
            q = math.sqrt(delta_sat-k*k)
            for depth in (2., 4., 8., 12., 16., 20., 30.):
                thickness = max(depth/q, 8*ell_wall)
                state = shell(params, radius, thickness)
                if state is None:
                    continue
                delta = params.kappa*state['rho_ev2']
                k, q_eq, omega, log_t, log_rate = leakage(radius, thickness, delta)
                if -log_rate > 600:
                    # Keep the representable log-scaled region for the cycle diagnostics.
                    continue
                tau = HBAR_EV_S*math.exp(-log_rate)
                forward, reverse, resid = magnetic_slab(omega, 10, 8.107870515998862)
                matched = magnetic_slab(omega, 10, 8.107870515998862, MASS_PHI_EV)
                cycle = reciprocal_cycle(state['energy_j'], state['mass_kg'], tau, forward, reverse)
                port_efficiency = reciprocal_cycle(1., 1., tau, 1., 1.)['roundtrip_efficiency']
                rows.append({
                    'set': name, 'radius_m': radius*HBARC_EV_M, 'thickness_m': thickness*HBARC_EV_M,
                    'saturation_threshold_radius_m': threshold*HBARC_EV_M,
                    'wall_mass_ev': math.sqrt(MASS_PHI_EV**2+delta), 'omega_ev': omega,
                    'kR': k*radius, 'qR': q_eq*radius, 'qd': q_eq*thickness, 'log_transmission': log_t,
                    'tau_s': tau, 'quality_factor': omega*math.exp(-log_rate),
                    'rho_over_cutoff': state['rho_fraction_cutoff'],
                    'monopole_soft_ev3': state['monopole_soft_ev3'],
                    'quadrupole_inner_ev': state['quadrupole_inner_ev'],
                    'capacity_j': state['energy_j'], 'mana_mass_kg': state['mass_kg'],
                    'capacity_j_m3': state['energy_density_j_m3'],
                    'capacity_j_kg_mana': state['energy_j']/state['mass_kg'],
                    'vacuum_T': forward, 'matched_plasma_T': matched[0],
                    'matched_roundtrip_efficiency': matched[0]*matched[1]*port_efficiency,
                    'flux_residual': max(resid, matched[2]), **cycle,
                })
    return rows


def stability_scan():
    r, d = 2/HBARC_EV_M, .55/HBARC_EV_M
    state = shell(SETS['B'], r, d)
    rows = []
    for displacement in np.linspace(-.18, .18, 25):
        shape_e, _ = quadrupole_energy_change(r, d, state, displacement)
        rows.append({'displacement': displacement,
                     'monopole_delta_ev': fixed_volume_energy_change(r, d, state, displacement),
                     'quadrupole_delta_ev': shape_e})
    # Compare numerical quadrupole curvature to the analytic RMS-normalized result.
    epsilon = .005
    e_plus, k_full = quadrupole_energy_change(r, d, state, epsilon)
    e_minus, _ = quadrupole_energy_change(r, d, state, -epsilon)
    _, k_coarse = quadrupole_energy_change(r, d, state, epsilon, order=6)
    shape_error = abs((e_plus+e_minus)*2.5/(epsilon**2*state['quadrupole_inner_ev'])-1)
    return rows, state, {'relative_quadrupole_error': shape_error, 'shape_basis_difference': abs(k_coarse-k_full),
                         'shape_factors_l2_to_l12': [shape_factor(ell) for ell in range(2, 13)]}


def pair_scan():
    rows = []
    for name, params in SETS.items():
        cs = math.sqrt(float(eos(params, params.rho_sat_ev2)['cs2']))
        for radius_m in (1e-5, 1e-4, 3e-4, 1e-3, 1.3e-3, 1.4e-3, 1e-2, .1, 1.):
            radius = radius_m/HBARC_EV_M
            omega = np.pi*cs/radius
            wall_ratio = radius/(math.log(9)*interface(params)[0])
            born = pair_rate(params, radius, omega)
            distorted = pair_rate(params, radius, omega, distorted=True)
            rows.append({'set': name, 'radius_m': radius_m, 'omega_ev': omega,
                         'radius_over_interface_width': wall_ratio, 'threshold_open': bool(omega > 2*MASS_PHI_EV),
                         'hydrodynamic_scale_separated': bool(wall_ratio >= 10),
                         'max_pR_bound': radius*math.sqrt(max(0., (omega-2*MASS_PHI_EV)*omega)),
                         'barrier_strength_R2': params.kappa*params.rho_sat_ev2*radius**2,
                         'born_rate_ev': born, 'distorted_s_wave_rate_ev': distorted,
                         'distorted_s_wave_tau_s': HBAR_EV_S/distorted if distorted > 0 else None})
    return rows


def save_figure(fig, filename):
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message=r'.*[Gg]lyph.*missing.*')
        fig.tight_layout()
        for artist in fig.findobj(matplotlib.text.Text):
            if not artist.get_text().isascii():
                raise ValueError('Figure labels must be ASCII')
        fig.savefig(FIGURES/filename, dpi=150)
    plt.close(fig)


def make_figures(scan, stability, profile, history, pairs, floquet_rows):
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in SETS:
        sample = [row for row in scan if row['set'] == name and 10 < row['qd'] < 22]
        axes[0].scatter([row['radius_m'] for row in sample], [row['tau_s'] for row in sample], s=12, label=name)
        axes[1].scatter([row['tau_s'] for row in sample], [max(row['roundtrip_efficiency'], 1e-32) for row in sample], s=12)
    axes[0].set(xscale='log', yscale='log', xlabel='Inner radius (m)', ylabel='Tunnel lifetime (s)')
    axes[1].set(xscale='log', yscale='log', xlabel='Tunnel lifetime (s)', ylabel='Day-cycle efficiency (floor 1e-32)')
    axes[0].legend(title='Set')
    save_figure(fig, 'leakage_and_cycle.png')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, label in [('monopole_delta_ev', 'Radial'), ('quadrupole_delta_ev', 'Quadrupole')]:
        axes[0].plot([row['displacement'] for row in stability], [row[key] for row in stability], label=label)
    axes[0].set(xlabel='Fractional displacement', ylabel='Energy change (eV)')
    axes[0].legend()
    x, f, a = profile
    axes[1].plot(x*HBARC_EV_M/MASS_PHI_EV, f*f, label='Mana density / saturation')
    axes[1].plot(x*HBARC_EV_M/MASS_PHI_EV, a/np.max(np.abs(a)), label='Scalar amplitude / peak')
    axes[1].set(xlabel='Radius (m)', ylabel='Normalized field')
    axes[1].legend()
    save_figure(fig, 'stability_and_profiles.png')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in SETS:
        sample = [row for row in pairs if row['set'] == name and row['distorted_s_wave_rate_ev'] > 0]
        axes[0].plot([row['radius_m'] for row in sample], [row['distorted_s_wave_rate_ev'] for row in sample], 'o-', label=name)
    axes[0].set(xscale='log', yscale='log', xlabel='Droplet radius (m)', ylabel='Pair width estimate (eV)')
    axes[0].legend(title='Set')
    axes[1].plot([row['pump'] for row in floquet_rows], [row['exponent'] for row in floquet_rows])
    axes[1].axhline(0, color='gray')
    axes[1].set(xlabel='Pump frequency / mode frequency', ylabel='Floquet exponent / mode frequency')
    save_figure(fig, 'pair_emission_and_floquet.png')
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([row[0] for row in history], [row[3]-1 for row in history], label='Scalar sector')
    ax.plot([row[0] for row in history], [row[2] for row in history], label='Total energy')
    ax.set(xlabel='Time (inverse scalar mass)', ylabel='Fractional energy change')
    ax.legend()
    save_figure(fig, 'coupled_time_evolution.png')


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    scan = cavity_scan()
    stability, state, shape = stability_scan()
    pairs = pair_scan()
    floquet_rows = [{'pump': float(pump), 'exponent': floquet(pump, 1., .08, .01)}
                    for pump in np.linspace(1.9, 2.1, 41)]
    r, d = 2/HBARC_EV_M, .55/HBARC_EV_M
    p = SETS['B']
    coarse, *_ = radial_bvp(p, r, d, state, 400, 1e-4)
    bvp, x, f, a, profile = radial_bvp(p, r, d, state, 600, 2e-5)
    if not (bvp['converged'] and coarse['converged']):
        raise RuntimeError(f'Radial BVP failed: {coarse}, {bvp}')
    outgoing = smooth_wall_leakage(p, bvp, r, x[-1], profile)
    outgoing_coarse = smooth_wall_leakage(p, bvp, r, x[-1], profile, tolerance=2e-8)
    outgoing['tau_s'] = HBAR_EV_S/outgoing['width_ev']
    outgoing['width_relative_integration_difference'] = abs(outgoing['width_ev']/outgoing_coarse['width_ev']-1)
    time_checks = []
    for cells, courant in ((1000, .2), (1000, .1), (2000, .2), (2000, .1)):
        result, history = radial_evolution(p, bvp, x[-1], profile, cells, courant, 24.)
        time_checks.append(result)
    pole_width_ratios = []
    delta = p.kappa*state['rho_ev2']
    decay = leakage(r, d, delta)[1]
    for depth in (2, 4, 8, 12):
        ratio, shift = outgoing_mode(r, depth/decay, delta)
        pole_width_ratios.append({'qd': depth, 'exact_to_estimated_width': ratio, 'omega_shift_ev': shift})
    vacuum_ref = magnetic_slab(2., 10., 8.107870515998862)
    summary = {
        'scope': 'Fixed-action hard-wall shell; radial averaged BVP and closed-box nonlinear dynamics; shape-matched passive port',
        'scalar_baseline': {'mass_ev': MASS_PHI_EV, 'g_times_electron_mass': 1e-5},
        'scan_count': len(scan), 'scan_by_set': {name: {
            'day_survival_candidates': sum(row['set'] == name and row['tau_s'] >= 86400 for row in scan),
            'best_vacuum_day_cycle': max((row for row in scan if row['set'] == name), key=lambda row: row['roundtrip_efficiency']),
            'best_hard_wall_day_candidate': max((row for row in scan if row['set'] == name
                                                 and row['qR'] >= 10 and row['tau_s'] >= 86400),
                                                key=lambda row: row['roundtrip_efficiency']),
            } for name in SETS},
        'mode_discretization_relative_errors': spectral_check(), 'pole_width_ratios': pole_width_ratios,
        'shape': shape, 'radial_bvp': bvp, 'radial_bvp_coarse': coarse, 'smooth_outgoing': outgoing,
        'bvp_relative_omega_difference': abs(bvp['omega_ev']/coarse['omega_ev']-1),
        'time_checks': time_checks, 'hard_wall_set_B_state': state,
        'set_B_step_tau_s': HBAR_EV_S*math.exp(-leakage(r, d, delta)[-1]),
        'vacuum_2ev_benchmark': dict(zip(('forward', 'reverse', 'flux_residual'), vacuum_ref)),
        'max_converter_flux_residual': max(row['flux_residual'] for row in scan),
        'best_matched_roundtrip': max(row['matched_roundtrip_efficiency'] for row in scan),
        'ideal_fixed_port_bound': math.expm1(-math.log1p(2/86400.))**2*math.exp(-86400*math.log1p(2/86400.)),
        'difference_drive': {'resonant_numeric_and_analytic': difference_drive(1.),
                             'detuned_numeric_and_analytic': difference_drive(.9)},
        'floquet_at_resonance': {str(h): floquet(2., 1., h, .01) for h in (0., .02, .04, .08)},
        'floquet_secondary_band': {str(float(pump)): floquet(pump, 1., .2, .0002)
                                   for pump in np.linspace(.99, 1.01, 21)},
        'glyph_warnings': 0,
    }
    save_csv('cavity_scan.csv', scan)
    save_csv('shape_energy.csv', stability)
    save_csv('pair_rates.csv', pairs)
    save_csv('floquet.csv', floquet_rows)
    save_csv('radial_profile.csv', [dict(radius_m=xx*HBARC_EV_M/MASS_PHI_EV, density_fraction=ff**2, phi_ev=aa*bvp['field_scale_ev'])
                                   for xx, ff, aa in zip(x, f, a)])
    names = ('time_m_phi', 'charge_error', 'energy_error', 'scalar_energy_ratio')
    save_csv('evolution.csv', [dict(zip(names, row)) for row in history])
    make_figures(scan, stability, (x, f, a), history, pairs, floquet_rows)
    versions = f'Python {platform.python_version()}\nNumPy {np.__version__}\nSciPy {scipy.__version__}\nMatplotlib {matplotlib.__version__}\nBackend {matplotlib.get_backend()}\nGlyph warnings 0\n'
    (RESULTS/'environment.txt').write_text(versions, encoding='utf-8')
    (RESULTS/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(f'Task 3: {len(scan)} geometries, {len(pairs)} pair-rate samples, 6 CSV and 4 PNG outputs')
    print(f'Set B radial BVP: residual {bvp["rms_residual"]:.3e}, omega {bvp["omega_ev"]:.9e} eV')
    print(f'Set B outgoing smooth-wall lifetime: {outgoing["tau_s"]:.6g} s')
    print(f'Finest time evolution: U(1) {time_checks[-1]["charge_error"]:.3e}, energy {time_checks[-1]["energy_error"]:.3e}')
    print(f'Spectral errors: {summary["mode_discretization_relative_errors"]}')
    print(f'Maximum converter flux residual: {summary["max_converter_flux_residual"]:.3e}')
    print(f'One-day passive cycle: ideal bound {summary["ideal_fixed_port_bound"]:.3e}, best matched {summary["best_matched_roundtrip"]:.3e}')
    print('Glyph warnings: 0')


if __name__ == '__main__':
    main()
