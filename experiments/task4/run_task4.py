"""Regenerate the Task 4 simulation tables, diagnostics and figures."""

import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
import warnings

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import scipy

from experiments.task4.dynamics import Units, convergence, evolve, linear_benchmark
from experiments.task4.physics import (
    BODIES, SETS, capillary_rate, capture_scales,
    exact_modes, exact_relativistic_eos, hydrostatic_profile, instabilities,
    morphology, saturation_properties,
)
from experiments.task4.transport import ENVIRONMENTS, exact_center_fraction, solve_depletion

DATA = ROOT / 'results' / 'task4'
FIGURES = ROOT / 'results' / 'figures' / 'task4'
PHASES = (('Spinodal', 0.3), ('Metastable tension', 0.8), ('Stiff superfluid', 1.2))


def write_table(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (DATA / f'{name}.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, name):
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message=r'(?i).*glyph.*missing.*')
        fig.canvas.draw()
        for artist in fig.findobj(Text):
            if not artist.get_text().isascii():
                raise ValueError(f'Non-ASCII figure label: {artist.get_text()!r}')
        fig.savefig(FIGURES / f'{name}.png', dpi=150, metadata={'Title': name, 'Language': 'en'})
    plt.close(fig)


def stability_figure():
    fig, (ax, cap) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    z = np.linspace(0, 2, 220)
    for params in (SETS[0], SETS[-1]):
        for phase, ratio in PHASES:
            eos = exact_relativistic_eos(ratio*params.rho_sat_ev2, params.mass_ev,
                                         params.lam4_phys, params.c6_ev_m2)
            a = float(eos['rho'] * eos['d2V_drho2'])
            mode, _ = exact_modes(z*np.sqrt(abs(a)), float(eos['mu_rel']), a)
            ax.plot(z, mode/(a*a/params.mass_ev**2), label=f'{params.name}: {phase}',
                    ls='-' if params.name == 'A' else '--')
    ax.axhline(0, color='0.3', linewidth=0.7)
    ax.set(xlabel='Wavenumber / stiffness scale', ylabel='Scaled squared frequency', ylim=(-0.5, 4))
    ax.legend(fontsize=8)
    cap.plot(z, capillary_rate(z, 1))
    cap.set(xlabel='Wavenumber x cylinder radius', ylabel='Growth rate x capillary time',
            title='Free cylinder in vacuum')
    save_figure(fig, 'dispersion_and_breakup')


def evolution_figure(frames):
    fig, axes = plt.subplots(1, len(frames), figsize=(12, 3.2), layout='constrained')
    for axis, (moment, density) in zip(axes, sorted(frames.items())):
        field = axis.imshow(density, origin='lower', extent=(0, 32, 0, 32), vmin=0, vmax=1.3, cmap='viridis')
        axis.set(title=f'Time {moment:g}', xlabel='Scaled x', ylabel='Scaled y')
    fig.colorbar(field, ax=axes, label='Density / saturation density', shrink=0.8)
    save_figure(fig, 'spinodal_evolution')


def body_profiles():
    fig, axes = plt.subplots(3, 2, figsize=(9, 8), layout='constrained')
    records = []
    stations = {0: 'Center', 0.99: 'Near surface interior', 1: 'Surface',
                1.001: 'Low atmosphere', 1.02: 'Imposed liquid edge', 2: 'Near space', 20: 'Distant space'}
    radii = np.unique(np.r_[np.linspace(0, 2, 401), list(stations)])
    for body, (liquid_ax, gas_ax) in zip(BODIES, axes):
        for params in SETS:
            sat = saturation_properties(params)
            dense, tracer, degeneracy = hydrostatic_profile(params, body, radii*body.radius_m)
            relative_dense = dense/sat['n_sat_m3']
            _, reservoir_density, _ = hydrostatic_profile(params, body, np.array([np.inf]))
            tracer_enhance = tracer / reservoir_density[0]
            for index, r in enumerate(radii):
                records.append(dict(body=body.name, set=params.name, radius_over_body_radius=float(r),
                                    station=stations.get(r, ''),
                                    potential_m2_s2=float(body.potential(r*body.radius_m)),
                                    dense_n_m3=float(dense[index]), tracer_n_m3=float(tracer[index]),
                                    tracer_enhancement=float(tracer_enhance[index]),
                                    tracer_degeneracy=float(degeneracy[index]),
                                    bulk_gravity_relative_to_binding=(body.radius_m/sat['R_grav_bulk_m'])**2))
            inside = radii <= 1.02
            liquid_ax.plot(radii[inside], relative_dense[inside]-1, label=params.name, alpha=0.8)
            gas_ax.plot(radii, tracer_enhance-1, label=params.name, alpha=0.8)
        liquid_ax.set(title=f'{body.name}: equilibrium liquid', ylabel='Liquid density excess', xlabel='Radius / body radius')
        gas_ax.set(title=f'{body.name}: thermal tracer', ylabel='Tracer density excess', xlabel='Radius / body radius', xlim=(0, 2), yscale='log')
    axes[0, 0].legend(title='Set')
    axes[0, 1].legend(title='Set')
    save_figure(fig, 'body_profiles')
    return records


def transport_runs():
    metrics = []
    histories = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
    for environment, ax in zip(ENVIRONMENTS, axes):
        for damkohler in (0.1, 1, 10, 100):
            for gravity in ((False, True) if environment.gravitating else (False,)):
                measurement, history = solve_depletion(environment, damkohler, gravity=gravity)
                metrics.append(measurement)
                histories.extend(history)
                if damkohler == 10:
                    ax.semilogx([r['time_s'] for r in history[1:]], [r['mean_fraction'] for r in history[1:]],
                                label='Gravity' if gravity else 'No gravity')
        ax.set(title=environment.name, xlabel='Time after sink removal (s)', ylabel='Fraction of equilibrium density')
        ax.legend()
    save_figure(fig, 'depletion_and_recovery')
    err = []
    for resolution in (8, 16, 32):
        result, _ = solve_depletion(ENVIRONMENTS[0], 4, resolution)
        err.append(abs(result['min_steady_fraction']-exact_center_fraction(4)))
    return metrics, histories, err


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams['axes.unicode_minus'] = False
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    scipy=scipy.__version__, matplotlib=matplotlib.__version__, backend=str(matplotlib.get_backend()))
    (DATA / 'environment.txt').write_text(''.join(f'{k}={v}\n' for k, v in versions.items()), encoding='utf-8')
    dispersion = [instabilities(params, phase, ratio, 2*body.radius_m) | {'box_body': body.name}
                  for params in SETS for phase, ratio in PHASES for body in BODIES]
    capture = [capture_scales(body, speed) for body in BODIES for speed in (10_000, 30_000, 220_000)]
    patterns = [morphology(params) for params in SETS]
    stability_figure()
    rows, frames, errors = evolve()
    evolution_figure(frames)
    controls = {}
    for name, density in (('Metastable tension', 0.8), ('Stiff superfluid', 1.2)):
        control_rows, _, control_err = evolve(72, duration=16, density=density, snapshot_times=())
        controls[name] = dict(max_density_std=max(row['density_std'] for row in control_rows), **control_err)
        rows.extend({'case': name, **row} for row in control_rows)
    for row in rows:
        row.setdefault('case', 'Spinodal')
        row['time_s_A'] = row['time']*Units.from_params(SETS[0]).time_s
    profiles = body_profiles()
    sinks, recovery, depletion_grid = transport_runs()
    tables = dict(dispersion=dispersion, capture=capture, morphology=patterns, evolution=rows,
                  body_profiles=profiles, sink_equilibria=sinks, recovery=recovery)
    for name, table in tables.items():
        write_table(name, table)
    spatial_time = convergence()
    linear = linear_benchmark()
    summary = dict(versions=versions, parameter_sets=[asdict(params) for params in SETS],
                   task1_summary_sha256=hashlib.sha256((ROOT/'results'/'task1'/'summary.json').read_bytes()).hexdigest(),
                   task4_scripts_sha256={file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                                          for file in sorted(Path(__file__).parent.glob('*.py'))},
                   dimensionless_units={p.name: asdict(Units.from_params(p)) for p in SETS[:-1]},
                   dispersion=dispersion, capture=capture, morphology=patterns,
                   conservation=errors, convergence=spatial_time, linear_comparison=linear,
                   stable_controls=controls, sink_equilibria=sinks, sink_grid_abs_errors=depletion_grid,
                   figures=['dispersion_and_breakup', 'spinodal_evolution', 'body_profiles', 'depletion_and_recovery'],
                   glyph_warnings=0, table_rows={name: len(records) for name, records in tables.items()})
    (DATA / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(conservation=errors, convergence=spatial_time, linear_comparison=linear,
                          sink_grid_abs_errors=depletion_grid, glyph_warnings=0), indent=2))
    print(f'Wrote {len(tables)} CSV tables and {len(summary["figures"])} PNG figures.')


if __name__ == '__main__':
    main()
