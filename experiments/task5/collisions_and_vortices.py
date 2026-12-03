"""Cubic-quintic GP dynamics in saturation units (density 1, sound speed 2)."""

import math

import numpy as np
from scipy.fft import fftfreq, fftn, ifftn
from scipy.integrate import solve_bvp, trapezoid
from scipy.ndimage import label, shift


class Grid:
    def __init__(self, ndim, size, width):
        self.ndim = ndim
        self.size = size
        self.width = width
        self.dx = width / size
        self.dv = self.dx ** ndim
        points = (np.arange(size) - size // 2) * self.dx
        freq = 2 * np.pi * fftfreq(size, self.dx)
        self.xy = np.meshgrid(*([points] * ndim), indexing="ij", sparse=True)
        self.k = np.meshgrid(*([freq] * ndim), indexing="ij", sparse=True)
        self.r = np.sqrt(sum(axis ** 2 for axis in self.xy))
        self.k_sq = sum(axis ** 2 for axis in self.k)
        k_sq_max = float(np.max(self.k_sq))
        # Leave margin below the first split-step resonance of the kinetic phase.
        self.phase_limited_step = 0.8 * math.pi / k_sq_max if k_sq_max else math.inf

    def droplet(self, radius):
        psi = np.sqrt(1 / (1 + np.exp(2 * (self.r - radius))))
        norm = np.sqrt(np.sum(psi ** 2))
        step = 0.04
        kinetic = np.exp(-step * self.k_sq)
        for _ in range(90):
            density = abs(psi) ** 2
            psi = ifftn(kinetic * fftn(psi * np.exp(step * (4 * density - 3 * density ** 2))))
            psi *= norm / np.sqrt(np.sum(abs(psi) ** 2))
        return psi.real

    def evolve(self, psi, duration, step, observe):
        count = math.ceil(duration / min(step, self.phase_limited_step))
        dt = duration / count
        kinetic = np.exp(-1j * dt * self.k_sq)
        observations = [{**observe(0.0, psi), "time_step": dt}]
        stride = max(1, count // 12)
        for iteration in range(1, count + 1):
            density = abs(psi) ** 2
            psi = psi * np.exp(0.5j * dt * (4 * density - 3 * density ** 2))
            psi = ifftn(kinetic * fftn(psi))
            density = abs(psi) ** 2
            psi *= np.exp(0.5j * dt * (4 * density - 3 * density ** 2))
            if iteration % stride == 0 or iteration == count:
                observations.append({**observe(iteration * dt, psi), "time_step": dt})
        return observations, psi

    def diagnostics(self, time, psi):
        density = abs(psi) ** 2
        potential = density ** 2 * (density - 2)
        transform = fftn(psi)
        wave_grad = [ifftn(1j * k * transform) for k in self.k]
        gradient_energy = sum(abs(partial) ** 2 for partial in wave_grad)
        currents = [(psi.conj() * partial).imag for partial in wave_grad]
        energy_density = gradient_energy + potential
        mass = float(density.sum() * self.dv)
        energy = float(energy_density.sum() * self.dv)
        pieces, count = label(density > 0.35)
        piece_mass = np.bincount(pieces.ravel(), weights=density.ravel(), minlength=count + 1)
        core_ids = np.flatnonzero(piece_mass[1:] * self.dv > 0.055 * mass) + 1
        radiating = density < 0.04
        # Core moments measured in each connected component's center-of-mass frame.
        orbital_energy = 0.0
        central_moment = 0.0
        quadrupole = 0.0
        shear = 0.0
        for core_id in core_ids:
            mask = pieces == core_id
            weights = density[mask]
            core_mass = piece_mass[core_id]
            momenta = [current[mask].sum() for current in currents]
            orbital_energy += sum(momentum ** 2 for momentum in momenta) / core_mass * self.dv
            axes = [np.broadcast_to(axis, density.shape)[mask] for axis in self.xy]
            displacements = [axis - np.average(axis, weights=weights) for axis in axes]
            variance = [np.dot(weights, delta ** 2) for delta in displacements]
            central_moment += sum(variance) * self.dv
            quadrupole += (variance[0] - variance[1]) * self.dv
            shear += 2 * np.dot(weights, displacements[0] * displacements[1]) * self.dv
        dilute_energy = float(energy_density[radiating].sum() * self.dv)
        return {"time": time, "norm": mass, "energy": energy, "cores": len(core_ids),
                "core_norm_fraction": float(piece_mass[core_ids].sum() * self.dv / mass),
                "dilute_norm_fraction": float(density[radiating].sum() * self.dv / mass),
                "dilute_energy": dilute_energy, "remaining_internal_energy": float(energy - dilute_energy - orbital_energy),
                "core_translation_energy": float(orbital_energy), "breathing_moment": float(central_moment / mass),
                "quadrupole_moment": float(math.hypot(quadrupole, shear) / mass),
                "transverse_position_moment": float((density * self.xy[0] * self.xy[1]).sum() * self.dv / mass)}


def residuals(history):
    return {key + "_max_rel_drift": max(abs(row[key] / history[0][key] - 1) for row in history)
            for key in ("norm", "energy")}


def run_collision(grid, droplet, speed_ratio, phase, impact, duration, dt, center):
    shift_y = impact / (2 * grid.dx)
    left = shift(droplet, (-center / grid.dx, shift_y, *([0] * (grid.ndim - 2))), order=3)
    right = shift(droplet, (center / grid.dx, -shift_y, *([0] * (grid.ndim - 2))), order=3)
    boost = speed_ratio * grid.xy[0]
    psi = left * np.exp(1j * boost) + right * np.exp(1j * (phase - boost))
    return grid.evolve(psi, duration, dt, grid.diagnostics)


def classify_collision(history, impact):
    last = history[-3:]
    counts = {row["cores"] for row in last}
    if len(counts) != 1:
        return "transient"
    (count,) = counts
    if count == 1:
        return "single_remnant"
    if count > 2:
        return "fragmented"
    if count == 0:
        return "dispersed"
    if impact:
        shear = last[-1]["transverse_position_moment"]
        if shear > 0:
            return "two_remnants_crossed"
        return "two_remnants_deflected"
    return "two_remnants_head_on"


def vortex_profile(q, mesh=200, outer=16.0):
    radius = np.linspace(0.002, outer, mesh)
    cavity = 1 / np.sqrt(1 + np.exp(-2 * (radius - 2 * q * q)))
    initial = np.tanh(radius) ** q * cavity

    def equation(r, y):
        f, derivative = y
        return np.array([derivative, -derivative / r + q * q * f / r ** 2 + f * (1 - 4 * f ** 2 + 3 * f ** 4)])

    def boundary(inner, edge):
        return [inner[1] - q * inner[0] / radius[0], edge[0] - 1]

    solution = solve_bvp(equation, boundary, radius, [initial, np.gradient(initial, radius)],
                         tol=1e-7, max_nodes=8000)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution


def winding_count(psi, grid, core_radius):
    phase = np.angle(psi)
    winding = np.zeros_like(phase)
    for axis, offset, sign in ((0, (0, 0), 1), (1, (-1, 0), 1),
                               (0, (0, -1), -1), (1, (0, 0), -1)):
        diff = np.roll(phase, -1, axis=axis) - phase
        wrapped = (diff + np.pi) % (2 * np.pi) - np.pi
        winding += sign * np.roll(wrapped, offset, axis=(0, 1))
    # A multiply charged core can occupy adjacent plaquettes on a discrete mesh.
    charges = np.where(grid.r < core_radius, np.rint(winding / (2 * np.pi)), 0).astype(int)
    clusters, _ = label(charges != 0, structure=np.ones((3, 3), dtype=int))
    cluster_charge = np.bincount(clusters.ravel(), weights=charges.ravel())[1:]
    return int(np.count_nonzero(cluster_charge == 1)), int(np.count_nonzero(cluster_charge == 2)), int(charges.sum())


def run_vortex(grid, solution, q, dt):
    theta = np.arctan2(grid.xy[1], grid.xy[0])
    amplitude = solution.sol(np.clip(grid.r, 0.002, 16))[0]
    psi = amplitude * np.exp(1j * q * theta) * np.sqrt(1 / (1 + np.exp(2 * (grid.r - 13))))
    # Resolve the central singular point without artificially adding a pinned phase constraint.
    psi[grid.r == 0] = 0
    psi *= 1 + 0.025 * np.cos(2 * theta) * np.exp(-(grid.r / 5) ** 2)

    def observe(time, field):
        n1, n2, charge = winding_count(field, grid, 11)
        return {**grid.diagnostics(time, field), "q1_count": n1, "q2_count": n2, "net_charge": charge}

    return grid.evolve(psi, 18.0, dt, observe)


def run_dynamics():
    rows = []
    evolution = []
    profiles = []
    summary = {"sound_speed": 2.0, "collision_halving": {}, "vortices": {}}
    for dimension, size, width, radius, center in ((2, 96, 48, 5, 9), (3, 40, 36, 4.5, 7)):
        grid = Grid(dimension, size, width)
        droplet = grid.droplet(radius)
        fine_grid = Grid(dimension, 2 * size, width)
        for ratio in (0.30, 0.70, 1.35) if dimension == 2 else (0.70,):
            for phase in (0, np.pi / 2, np.pi):
                for impact in (0, 3) if dimension == 2 else (0, 2):
                    duration = center / (2 * ratio) + 5
                    refine = ratio == 0.70 and phase == 0 and impact == 0
                    dt = 0.01 if dimension == 2 else 0.05
                    if ratio > 1:
                        # The fast collisions can transiently compress the overlapping cores.
                        dt = 0.004
                    if refine:
                        # Compare at exactly the same dt when refining space alone.
                        dt = min(dt, fine_grid.phase_limited_step)
                    history, _ = run_collision(grid, droplet, ratio, phase, impact, duration, dt, center)
                    tail = history[len(history) // 2:]
                    tag = {"dimension": dimension, "v_over_v_landau": ratio, "phase_over_pi": phase / np.pi,
                           "impact_in_healing_units": impact}
                    end = history[-1]
                    rows.append({**tag, "time_step": end["time_step"],
                                 "outcome": classify_collision(history, impact), **residuals(history),
                                 "dilute_energy_change": end["dilute_energy"] - history[0]["dilute_energy"],
                                 "dilute_norm_change": end["dilute_norm_fraction"] - history[0]["dilute_norm_fraction"],
                                 "translation_energy_loss": history[0]["core_translation_energy"] - end["core_translation_energy"],
                                 "internal_energy_change": end["remaining_internal_energy"] - history[0]["remaining_internal_energy"],
                                 "breathing_peak_to_peak": float(np.ptp([row["breathing_moment"] for row in tail])),
                                 "max_quadrupole_excursion": max(abs(row["quadrupole_moment"] - history[0]["quadrupole_moment"]) for row in tail)})
                    evolution.extend({**tag, **row} for row in history)
                    if refine:
                        fine_droplet = fine_grid.droplet(radius)
                        fine, _ = run_collision(fine_grid, fine_droplet, ratio, phase, impact, duration, dt / 2, center)
                        temporal, _ = run_collision(grid, droplet, ratio, phase, impact, duration, dt / 2, center)
                        spatial, _ = run_collision(fine_grid, fine_droplet, ratio, phase, impact, duration, dt, center)
                        summary["collision_halving"][str(dimension)] = {
                            "coarse": residuals(history), "time_only": residuals(temporal),
                            "space_only": residuals(spatial), "both": residuals(fine),
                            "time_steps": {"coarse": end["time_step"], "time_only": temporal[-1]["time_step"],
                                           "space_only": spatial[-1]["time_step"], "both": fine[-1]["time_step"]},
                            "end_core_norm_differences": {"time_only": abs(end["core_norm_fraction"] - temporal[-1]["core_norm_fraction"]),
                                                           "space_only": abs(end["core_norm_fraction"] - spatial[-1]["core_norm_fraction"]),
                                                           "both": abs(end["core_norm_fraction"] - fine[-1]["core_norm_fraction"])},
                            "coarse_outcome": classify_collision(history, impact), "fine_outcome": classify_collision(fine, impact)}
    for q in (1, 2):
        solution = vortex_profile(q)
        fine_solution = vortex_profile(q, 400)
        r = np.linspace(0.002, 16, 600)
        f, derivative = fine_solution.sol(r)
        excess = 2 * np.pi * trapezoid(r * (derivative ** 2 + (q * f / r) ** 2 + f ** 2 * (1 - f ** 2) ** 2), r)
        core_radius = float(np.interp(0.5, f ** 2, r))
        angular_momentum = 2 * np.pi * q * trapezoid(r * f ** 2, r)
        profiles.extend({"q": q, "r": radius, "n": density} for radius, density in zip(r, f ** 2))
        coarse, _ = run_vortex(Grid(2, 88, 44), fine_solution, q, 0.01)
        fine, _ = run_vortex(Grid(2, 176, 44), fine_solution, q, 0.005)
        summary["vortices"][str(q)] = {"half_density_core_radius": core_radius, "grand_energy_r16": float(excess),
                                          "profile_refinement_error": float(max(abs(solution.sol(r)[0] - f))),
                                          "omega_crossing_r16": float(excess / angular_momentum),
                                          "coarse": residuals(coarse), "fine": residuals(fine),
                                          "time_steps": {"coarse": coarse[-1]["time_step"], "fine": fine[-1]["time_step"]},
                                          "coarse_final_winding": {key: coarse[-1][key] for key in ("q1_count", "q2_count", "net_charge")},
                                          "fine_final_winding": {key: fine[-1][key] for key in ("q1_count", "q2_count", "net_charge")}}
        profiles.extend({"q": q, "r": "", "n": "", **row} for row in fine)
    return summary, rows, evolution, profiles
