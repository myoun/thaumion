"""TOV sequences on the exact self-bound Model A branch."""

import math

import numpy as np
from scipy.constants import G, c, electron_volt, hbar
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from experiments.task1.model_a_physics import exact_relativistic_eos


def integrate_star(x_center, xi, max_step, tolerance=2e-9):
    """Integrate in h=log(mu/mu_surface), x=c6*rho/lambda4, epsilon0=M² lambda4/c6."""
    if x_center <= 0.75 or xi <= 3 / 16:
        raise ValueError("A positive-pressure center and nondegenerate surface are required")
    mu_surface_sq = 1 - 3 / (16 * xi)
    h_center = 0.5 * math.log1p((x_center - 0.75) * (x_center - 0.25) / (xi * mu_surface_sq))

    def matter(h):
        x = 0.5 + math.sqrt(0.0625 + xi * mu_surface_sq * math.expm1(2 * h))
        pressure = x * x * (2 / 3) * (x - 0.75) / xi
        energy = 2 * x + x * x * ((4 / 3) * x - 1.5) / xi
        return energy, pressure

    # Center series in delta=h_center-h. Using s=r² and v=m/r removes the surface singularity.
    energy, pressure = matter(h_center)
    delta = min(1e-10, h_center * 1e-5)
    s_center = 2 * delta / (energy / 3 + pressure)

    def rhs(h, state):
        s, v = state
        energy, pressure = matter(h)
        factor = -(1 - 2 * v) / (v + s * pressure)
        return [2 * s * factor, (s * energy - v) * factor]

    solution = solve_ivp(rhs, (h_center - delta, 0), [s_center, s_center * energy / 3],
                         method="DOP853", max_step=min(max_step, h_center / 8),
                         rtol=tolerance, atol=[tolerance * s_center, tolerance * s_center])
    if not solution.success:
        raise RuntimeError(solution.message)
    radius_sq, compactness = solution.y[:, -1]
    radius = math.sqrt(radius_sq)
    return {"x_center": x_center, "central_h": h_center, "mass": radius * compactness,
            "radius": radius, "compactness": compactness, "steps": len(solution.t) - 1}


def sequence(xi, max_step, tolerance):
    centers = 0.75 + np.geomspace(1e-5, 1e4, 75)
    track = [integrate_star(x, xi, max_step, tolerance) for x in centers]
    masses = np.array([row["mass"] for row in track])
    turns = np.flatnonzero((masses[1:-1] > masses[:-2]) & (masses[1:-1] > masses[2:])) + 1
    if not len(turns):
        raise RuntimeError("The central-density scan did not bracket a mass maximum")
    first = turns[0]
    optimum = minimize_scalar(lambda x: -integrate_star(x, xi, max_step, tolerance)["mass"],
                              bounds=(centers[first - 1], centers[first + 1]), method="bounded",
                              options={"xatol": 1e-7})
    if not optimum.success:
        raise RuntimeError(optimum.message)
    peak = integrate_star(optimum.x, xi, max_step, tolerance)
    track = sorted([*track, peak], key=lambda row: row["x_center"])
    for row in track:
        row["branch"] = "connected_stable" if row["x_center"] <= optimum.x else "after_first_turn"
    slopes = np.gradient([row["mass"] for row in track], [row["x_center"] for row in track])
    for row, slope in zip(track, slopes):
        row["d_mass_d_x"] = float(slope)
    return track, peak


def weak_gravity_error(xi):
    x_center = 0.75 + 1e-6
    star = integrate_star(x_center, xi, 0.01)
    center = exact_relativistic_eos(x_center, 1.0, 1 / xi, 1 / xi)
    surface = exact_relativistic_eos(0.75, 1.0, 1 / xi, 1 / xi)
    energy = float(surface["u_rel"])
    newton_r = math.sqrt(6 * float(center["pressure"]) / energy ** 2)
    newton_m = energy * newton_r ** 3 / 3
    return max(abs(star["radius"] / newton_r - 1), abs(star["mass"] / newton_m - 1))


def eft_cap(peak, params, cutoff, max_step=0.0125):
    x_limit = cutoff * params.lam6 / params.lam4_phys
    if x_limit <= 0.75:
        return {"cutoff": cutoff, "peak_in_cutoff": False, "star": None}
    peak_in_cutoff = peak["x_center"] <= x_limit
    star = peak if peak_in_cutoff else integrate_star(x_limit, params.xi, max_step)
    return {"cutoff": cutoff, "peak_in_cutoff": bool(peak_in_cutoff), "star": star}


def run_tov(sets):
    scales = {name: round(params.xi, 12) for name, params in sets.items()}
    sequences = {xi: sequence(xi, 0.0125, 2e-10) for xi in set(scales.values())}
    coarse_peaks = {xi: sequence(xi, 0.025, 2e-9)[1] for xi in sequences}
    rows = []
    summary = {}
    for name, params in sets.items():
        xi = scales[name]
        track, peak = sequences[xi]
        rho_scale = params.lam4_phys / params.c6_ev_m2
        energy_scale = params.mass_ev ** 2 * rho_scale
        energy_si = energy_scale * electron_volt ** 4 / (hbar * c) ** 3
        radius_scale = c ** 2 / math.sqrt(4 * math.pi * G * energy_si)
        mass_scale = c ** 2 * radius_scale / G
        cuts = [eft_cap(peak, params, limit) for limit in (0.1, 1.0)]

        def physical(row):
            return {**row, "set": name, "mass_kg": mass_scale * row["mass"],
                    "radius_m": radius_scale * row["radius"],
                    "rho_center_ev2": rho_scale * row["x_center"],
                    "rho_over_lambda2": row["x_center"] * params.lam4_phys / params.lam6}

        rows.extend(physical(row) for row in track)
        for cut in cuts:
            if cut["star"] is not None:
                cut["star"] = physical(cut["star"])
        coarse = coarse_peaks[xi]
        check_density = rho_scale * np.array([row["x_center"] for row in track])
        eos = exact_relativistic_eos(check_density, params.mass_ev, params.lam4_phys, params.c6_ev_m2)
        stable = [row for row in track if row["branch"] == "connected_stable"]
        summary[name] = {"xi": params.xi, "peak": physical(peak), "eft": cuts,
                         "min_radius_stable_m": radius_scale * min(row["radius"] for row in stable),
                         "max_sampled_stable_compactness": max(row["compactness"] for row in stable),
                         "max_cs2_on_scan": float(np.max(eos["cs2"])),
                         "newton_limit_rel_error": weak_gravity_error(params.xi),
                         "step_halving_rel_error": {key: abs(peak[key] / coarse[key] - 1)
                                                    for key in ("x_center", "mass", "radius", "compactness")}}
    return summary, rows
