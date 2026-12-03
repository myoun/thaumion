"""Dimensionless axion-type EM study using the Dedalus public API.

Run on one MPI rank from an installed copy of the fork:
    OMP_NUM_THREADS=1 python axion_em.py --output /tmp/thaumion-study

L_int = +g*phi*(E dot B), c=hbar=1, V = m**2*phi**2/2.
These are candidate assumptions, not adopted natural laws.
"""

import argparse
import hashlib
import json
import logging
import platform
from pathlib import Path

import dedalus
import dedalus.public as d3
import matplotlib
import numpy as np
import scipy
from mpi4py import MPI
from scipy.integrate import solve_ivp

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def evolve(name, resolution=64, timestep=0.02, duration=20.0,
           coupling=1.0, magnetic=1.0, electric=0.0,
           amplitude=1e-4, mass=1.0, packet=False, electric_seed=False):
    """Solve the transverse 1D Maxwell-scalar equations with full feedback."""
    length = 128.0 if packet else 2*np.pi
    coordinate = d3.Coordinate('x')
    distributor = d3.Distributor(coordinate, dtype=np.float64)
    basis = d3.RealFourier(coordinate, size=resolution,
                          bounds=(0, length), dealias=1.5)
    phi, pi, ey, ez, by, bz = [
        distributor.Field(name=label, bases=basis)
        for label in ('phi', 'pi', 'ey', 'ez', 'by', 'bz')]
    x = distributor.local_grid(basis)
    if packet:
        phi['g'] = amplitude*np.exp(-((x-length/2)/5)**2/2)*np.cos(2*(x-length/2))
        # Choose the free massive-field right-moving branch for the initial pulse.
        wavenumbers = 2*np.pi*np.fft.fftfreq(resolution, d=length/resolution)
        frequencies = np.sqrt(wavenumbers**2 + mass**2)
        pi['g'] = np.fft.ifft(-1j*np.sign(wavenumbers)*frequencies*np.fft.fft(phi['g'])).real
    else:
        phi['g'] = amplitude*np.cos(x)
    ez['g'] = electric
    bz['g'] = magnetic
    if electric_seed:
        bz['g'] += amplitude*np.cos(x)
    dx = lambda operand: d3.Differentiate(operand, coordinate)
    problem = d3.IVP([phi, pi, ey, ez, by, bz], namespace=locals())
    problem.add_equation('dt(phi) - pi = 0')
    problem.add_equation('dt(pi) - dx(dx(phi)) + mass**2*phi = coupling*(ey*by + ez*bz)')
    problem.add_equation('dt(ey) + dx(bz) = -coupling*pi*by + coupling*dx(phi)*ez')
    problem.add_equation('dt(ez) - dx(by) = -coupling*pi*bz - coupling*dx(phi)*ey')
    problem.add_equation('dt(by) - dx(ez) = 0')
    problem.add_equation('dt(bz) + dx(ey) = 0')
    solver = problem.build_solver(d3.RK443)
    fields = (phi, pi, ey, ez, by, bz)
    derivative = dx(phi)
    rows = []
    snapshots = []
    count = round(duration/timestep)
    cadence = max(1, round(0.2/timestep))
    for iteration in range(count+1):
        if iteration % cadence == 0 or iteration == count:
            for field in fields:
                field.change_scales(1.5)
            derivative_value = derivative.evaluate()
            derivative_value.change_scales(1.5)
            a, p, electric_y, electric_z, magnetic_y, magnetic_z = [
                field['g'].copy() for field in fields]
            scalar_energy = 0.5*length*np.mean(p*p + derivative_value['g']**2 + mass*mass*a*a)
            # Mean Bz is conserved on this periodic domain. Subtract its constant
            # energy analytically to resolve very small perturbation energies.
            em_energy = 0.5*length*np.mean(electric_y**2 + electric_z**2 + magnetic_y**2 + (magnetic_z-magnetic)**2)
            grid = distributor.local_grid(basis, scale=1.5)
            rows.append((solver.sim_time, scalar_energy, em_energy,
                         2*np.mean(a*np.cos(grid)), 2*np.mean(electric_z*np.cos(grid)),
                         np.max(np.abs(a)), np.mean(magnetic_z)-magnetic,
                         0.5*length*np.mean(electric_y**2 + electric_z**2),
                         0.5*length*np.mean(magnetic_y**2 + (magnetic_z-magnetic)**2)))
            if packet:
                snapshots.append(0.5*(electric_y**2 + electric_z**2 + magnetic_y**2 + (magnetic_z-magnetic)**2))
        if iteration < count:
            solver.step(timestep)
    trajectory = np.asarray(rows)
    initial_energy = trajectory[0, 1] + trajectory[0, 2]
    total = trajectory[:, 1] + trajectory[:, 2]
    result = {
        'name': name, 'resolution': resolution, 'dt': timestep,
        'duration': duration, 'coupling': coupling, 'mass': mass,
        'background_B': magnetic, 'background_E': electric,
        'initial_amplitude': amplitude, 'length': length,
        'initial_energy_excluding_constant_B': float(initial_energy),
        'max_relative_energy_drift': float(np.max(np.abs(total-initial_energy))/initial_energy),
        'max_em_fraction': float(np.max(trajectory[:, 2])/initial_energy),
        'max_mean_B_error': float(np.max(np.abs(trajectory[:, 6]))),
        'final_phi_peak_over_initial_amplitude': float(trajectory[-1, 5]/amplitude),
    }
    if not electric_seed and not packet:
        strength = coupling*magnetic
        def linear_rhs(time, state):
            scalar, momentum, electric_mode, magnetic_mode = state
            return (momentum, -(1+mass*mass)*scalar+strength*electric_mode,
                    magnetic_mode-strength*momentum, -electric_mode)
        reference = solve_ivp(linear_rhs, (0, trajectory[-1, 0]),
                              (amplitude, 0, 0, 0), t_eval=trajectory[:, 0],
                              method='DOP853', rtol=1e-11, atol=amplitude*1e-12)
        result['linear_mode_max_error_over_amplitude'] = float(max(
            np.max(np.abs(trajectory[:, 3]-reference.y[0])),
            np.max(np.abs(trajectory[:, 4]-reference.y[2])))/amplitude)
    if packet:
        density = snapshots[-1]
        displacement = grid-length/2
        result['final_em_rms_distance_from_packet_center'] = float(np.sqrt(np.sum(density*displacement**2)/np.sum(density)))
        result['final_em_energy_centroid'] = float(np.sum(density*grid)/np.sum(density))
    if electric_seed:
        lower_frequency_squared = (2+mass*mass-np.sqrt(mass**4+4*(coupling*electric)**2))/2
        result['linear_frequency_squared_low_branch_k1'] = float(lower_frequency_squared)
        if lower_frequency_squared < 0:
            growth_rate = np.sqrt(-lower_frequency_squared)
            interval = (trajectory[:, 0] >= 5) & (trajectory[:, 0] <= 10)
            fitted_rate = np.polyfit(trajectory[interval, 0],
                                     np.log(np.abs(trajectory[interval, 3])), 1)[0]
            result['predicted_growth_rate'] = float(growth_rate)
            result['fitted_growth_rate'] = float(fitted_rate)
    return result, trajectory, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if MPI.COMM_WORLD.size != 1:
        parser.error('This diagnostic study requires exactly one MPI rank.')
    logging.getLogger().setLevel(logging.WARNING)
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [
        ('conversion_coarse', dict(resolution=128, timestep=0.04)),
        ('conversion_medium', dict(resolution=128, timestep=0.02)),
        ('conversion_space_check', dict(resolution=64, timestep=0.01)),
        ('conversion_fine', dict(resolution=128, timestep=0.01)),
        ('conversion_weak_coupling', dict(resolution=128, timestep=0.01,
                                          coupling=0.01, magnetic=100.0)),
        ('conversion_finite_amplitude', dict(resolution=128, timestep=0.01, amplitude=0.1)),
        ('no_coupling', dict(coupling=0.0, duration=10.0)),
        ('no_magnetic_background', dict(magnetic=0.0, duration=10.0)),
        ('electric_subcritical', dict(magnetic=0.0, electric=0.5, electric_seed=True,
                                      amplitude=1e-6, timestep=0.01, duration=12.0)),
        ('electric_supercritical', dict(magnetic=0.0, electric=2.0, electric_seed=True,
                                        amplitude=1e-6, timestep=0.01, duration=12.0)),
        ('electric_saturation', dict(resolution=128, magnetic=0.0, electric=2.0,
                                      electric_seed=True, amplitude=1e-6,
                                      timestep=0.01, duration=35.0)),
        ('electric_saturation_refined', dict(resolution=256, magnetic=0.0, electric=2.0,
                                              electric_seed=True, amplitude=1e-6,
                                              timestep=0.005, duration=35.0)),
        ('localized_packet', dict(resolution=512, timestep=0.02, duration=15.0,
                                  amplitude=0.01, packet=True)),
        ('localized_packet_refined', dict(resolution=1024, timestep=0.01, duration=15.0,
                                          amplitude=0.01, packet=True)),
    ]
    results = []
    trajectories = {}
    packet_snapshots = None
    for name, settings in cases:
        result, trajectory, snapshots = evolve(name, **settings)
        results.append(result)
        trajectories[name] = trajectory
        np.savetxt(args.output/f'{name}.csv', trajectory, delimiter=',',
                   header='time,scalar_energy,em_energy,phi_cos_mode,Ez_cos_mode,phi_peak,mean_B_error,electric_energy,magnetic_fluctuation_energy')
        print(json.dumps(result), flush=True)
        if snapshots:
            packet_snapshots = np.asarray(snapshots)
    by_name = {item['name']: item for item in results}
    reference = trajectories['conversion_fine']
    convergence = {}
    for name in ('conversion_coarse', 'conversion_medium'):
        current = trajectories[name]
        sampled = np.interp(current[:, 0], reference[:, 0], reference[:, 4])
        convergence[name+'_Ez_error_over_amplitude'] = float(np.max(np.abs(current[:, 4]-sampled))/1e-4)
    convergence['fixed_dt_spatial_Ez_error_over_amplitude'] = float(np.max(np.abs(trajectories['conversion_space_check'][:, 4]-reference[:, 4]))/1e-4)
    packet = trajectories['localized_packet']
    refined_packet = trajectories['localized_packet_refined']
    convergence['packet_em_energy_difference_over_initial_energy'] = float(np.max(np.abs(packet[:, 2]-refined_packet[:, 2]))/packet[0, 1])
    assert convergence['conversion_medium_Ez_error_over_amplitude'] < convergence['conversion_coarse_Ez_error_over_amplitude']
    assert convergence['fixed_dt_spatial_Ez_error_over_amplitude'] < 1e-8
    assert convergence['packet_em_energy_difference_over_initial_energy'] < 1e-3
    assert by_name['electric_saturation_refined']['max_relative_energy_drift'] < 1e-3
    assert by_name['localized_packet_refined']['max_relative_energy_drift'] < 1e-4
    assert by_name['conversion_fine']['max_relative_energy_drift'] < 1e-4
    assert by_name['conversion_fine']['linear_mode_max_error_over_amplitude'] < 1e-3
    assert by_name['no_coupling']['max_em_fraction'] < 1e-12
    assert by_name['no_magnetic_background']['max_em_fraction'] < 1e-12
    assert by_name['electric_subcritical']['final_phi_peak_over_initial_amplitude'] < 10
    unstable = by_name['electric_supercritical']
    assert abs(unstable['fitted_growth_rate']/unstable['predicted_growth_rate']-1) < 0.05
    payload = {
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'model': 'L = (E^2-B^2+pi^2-|grad phi|^2-m^2 phi^2)/2 + g phi E.B',
        'assumptions': 'dimensionless candidate; 1D transverse fields; periodic boundaries; no matter; no external power; one MPI rank',
        'versions': {'python': platform.python_version(), 'dedalus': dedalus.__version__,
                     'numpy': np.__version__, 'scipy': scipy.__version__},
        'cases': results, 'convergence': convergence,
    }
    (args.output/'results.json').write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    selected = trajectories['conversion_fine']
    energy = selected[0, 1]
    axes[0].plot(selected[:, 0], selected[:, 1]/energy, label='Thaumic field')
    axes[0].plot(selected[:, 0], selected[:, 2]/energy, label='Electromagnetic field')
    axes[0].set(xlabel='Dimensionless time', ylabel='Fraction of initial perturbation energy', title='Magnetic background: reversible transfer')
    axes[0].legend()
    for name in ('electric_subcritical', 'electric_supercritical'):
        selected = trajectories[name]
        axes[1].semilogy(selected[:, 0], selected[:, 5]/1e-6, label=name.replace('electric_', ''))
    axes[1].set(xlabel='Dimensionless time', ylabel='Thaumic amplitude / initial amplitude', title='Electric background: stability depends on field')
    axes[1].legend()
    axes[2].imshow(packet_snapshots, origin='lower', aspect='auto', extent=(0, 128, 0, 15))
    axes[2].set(xlabel='Dimensionless position', ylabel='Dimensionless time', title='Localized packet: EM fluctuation energy' )
    figure.savefig(args.output/'study.png', dpi=160)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    selected = trajectories['electric_saturation_refined']
    energy = selected[0, 1]+selected[0, 2]
    axis.plot(selected[:, 0], selected[:, 1]/energy, label='Thaumic field')
    axis.plot(selected[:, 0], selected[:, 7]/energy, label='Electric field')
    axis.plot(selected[:, 0], selected[:, 8]/energy, label='Magnetic field')
    axis.set(xlabel='Dimensionless time', ylabel='Fraction of initial total energy',
             title='Strong electric background: energy redistribution')
    axis.legend()
    figure.savefig(args.output/'electric_energy.png', dpi=160)
    plt.close(figure)
    print('All scientific checks passed.', flush=True)


if __name__ == '__main__':
    main()
