"""Periodic 2D split-step evolution of cubic-quintic GPP."""

from dataclasses import dataclass
import math

import numpy as np

from .physics import G_NEWTON, HBAR_EV_S, HBARC_EV_M, SETS, saturation_properties


@dataclass(frozen=True)
class Units:
    length_m: float
    time_s: float
    gamma: float

    @classmethod
    def from_params(cls, params):
        density = params.a_tree_ev_m2 / (2 * params.b_eff_ev_m5)
        binding_ev = params.a_tree_ev_m2 * density / 2
        time_s = HBAR_EV_S / binding_ev
        length_m = HBARC_EV_M / math.sqrt(2 * params.mass_ev * binding_ev)
        rho = saturation_properties(params)['rho_mass_rest_kg_m3']
        rho *= density / saturation_properties(params)['n_sat_ev3']
        return cls(length_m, time_s, 2 * math.pi * G_NEWTON * rho * time_s**2)


def wave_numbers(points, length):
    modes = 2 * math.pi * np.fft.fftfreq(points, d=length / points)
    return modes[:, None]**2 + modes[None, :]**2


def initial_state(points, density, mode=None, rms=0.005):
    if mode is not None:
        perturbation = math.sqrt(2) * rms * np.cos(2 * math.pi * mode * np.arange(points) / points)
        perturbation = np.broadcast_to(perturbation, (points, points))
    else:
        # The same band-limited white Fourier sample on all convergence grids.
        rng = np.random.default_rng(4204)
        coefficients = np.zeros((points, points), complex)
        for i in range(11):
            for j in range(-10, 11):
                if i*i + j*j > 100 or (i == 0 and j <= 0):
                    continue
                coefficient = rng.normal() + 1j * rng.normal()
                coefficients[i, j] = coefficient
                coefficients[-i, -j] = coefficient.conjugate()
        perturbation = np.fft.ifft2(coefficients).real
        perturbation *= rms / np.std(perturbation)
    return np.sqrt(density * (1 + perturbation)).astype(complex)


def evolve(points=144, dt=1/64, duration=50, length=32, density=0.3,
           gamma=None, mode=None, snapshot_times=(0, 10, 24, 50)):
    if gamma is None:
        gamma = Units.from_params(SETS[0]).gamma
    steps = round(duration / dt)
    dt = duration / steps
    k2 = wave_numbers(points, length)
    kinetic_step = np.exp(-1j * k2 * dt)
    inv_k2 = np.divide(1, k2, out=np.zeros_like(k2), where=k2 > 0)
    state = initial_state(points, density, mode, rms=1e-5 if mode is not None else 0.005)
    frames = {}
    wanted = {round(t / dt): t for t in snapshot_times if 0 <= t <= duration}
    wanted[steps] = duration

    def potential(n):
        return -gamma * np.fft.ifft2(np.fft.fft2(n) * inv_k2).real

    def rotate(field, amount):
        n = np.abs(field)**2
        return field * np.exp(-1j * amount * (-4*n + 3*n*n + potential(n)))

    def observe(field, t):
        n = np.abs(field)**2
        amplitude = np.fft.fft2(field) / field.size
        energy = np.sum(k2 * np.abs(amplitude)**2) + np.mean(-2*n*n + n**3 + n*potential(n)/2)
        spectrum = np.abs(np.fft.fft2(n - np.mean(n)))**2
        power = np.sum(spectrum)
        characteristic_k = np.sum(np.sqrt(k2)*spectrum) / power
        liquid = n[n >= 0.65]
        return dict(time=t, norm=float(n.mean()), energy=float(energy), density_std=float(n.std()),
                    max_density=float(n.max()), liquid_fraction=float(liquid.size / n.size),
                    liquid_mean_density=float(liquid.mean()) if liquid.size else None,
                    power_weighted_length=float(2*math.pi/characteristic_k),
                    selected_mode=float(abs(np.fft.fft2(n)[0, mode]) / n.size) if mode else None)

    diagnostics = []
    for step in range(steps + 1):
        if step == 0 or step % max(1, round(0.25/dt)) == 0 or step in wanted:
            diagnostics.append(observe(state, step * dt))
        if step in wanted:
            frames[wanted[step]] = np.abs(state)**2
        if step == steps:
            break
        state = rotate(state, dt/2)
        state = np.fft.ifft2(kinetic_step * np.fft.fft2(state))
        state = rotate(state, dt/2)
    norm = diagnostics[0]['norm']
    energy = diagnostics[0]['energy']
    errors = dict(norm=max(abs(row['norm']/norm-1) for row in diagnostics),
                  energy=max(abs(row['energy']/energy-1) for row in diagnostics))
    return diagnostics, frames, errors


def density_distance(coarse, fine):
    """Relative L2 density distance after restricting fine Fourier modes."""
    size = coarse.shape[0]
    start = (fine.shape[0] - size) // 2
    modes = np.fft.fftshift(np.fft.fft2(fine)) / fine.size
    restricted = np.fft.ifft2(np.fft.ifftshift(modes[start:start+size, start:start+size])).real * coarse.size
    return float(np.linalg.norm(restricted-coarse) / np.linalg.norm(restricted))


def linear_benchmark(points=64, dt=1/64, gamma=0.02, mode=4, length=32):
    rows, _, errors = evolve(points, dt, 5, length, 0.3, gamma, mode, ())
    k = 2 * math.pi * mode / length
    n = rows[0]['norm']
    rate = math.sqrt(2*n*gamma - k*k*(k*k + 2*n*(-4+6*n)))
    predicted_gain = math.cosh(rate*rows[-1]['time'])
    measured_gain = rows[-1]['selected_mode']/rows[0]['selected_mode']
    return dict(predicted_gain=predicted_gain, measured_gain=measured_gain,
                relative_error=abs(measured_gain/predicted_gain-1), **errors)


def convergence():
    time_errors = {}
    arrays = {}
    for dt in (1/16, 1/32, 1/64):
        _, frames, errors = evolve(96, dt, 8, snapshot_times=())
        arrays[dt] = frames[8]
        time_errors[str(dt)] = errors
    low = density_distance(arrays[1/16], arrays[1/32])
    high = density_distance(arrays[1/32], arrays[1/64])
    grids = {96: arrays[1/64]}
    for points in (72, 144):
        _, frames, _ = evolve(points, 1/64, 8, snapshot_times=())
        grids[points] = frames[8]
    return dict(time_coarse=low, time_fine=high, observed_time_order=math.log2(low/high),
                spatial_coarse=density_distance(grids[72], grids[96]),
                spatial_fine=density_distance(grids[96], grids[144]), time_invariants=time_errors)
