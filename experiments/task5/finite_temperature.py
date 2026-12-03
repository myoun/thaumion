"""Low-temperature liquid and ideal-vapor limits of Model A."""

from functools import lru_cache
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import gamma, zeta

from experiments.task1.model_a_physics import HBARC_EV_M, KB_EV_PER_K, saturation_properties


@lru_cache(maxsize=4)
def momentum_rule(order):
    nodes, weights = leggauss(order)
    return 6 * (nodes + 1), 6 * weights


def bose(energy_over_t):
    exponent = np.exp(-energy_over_t)
    return exponent / -np.expm1(-energy_over_t)


def relativistic_modes(k, rho, mu, curvature):
    """Positive roots of the phase/amplitude fluctuation determinant."""
    gap_term = rho * curvature + 2 * mu * mu
    upper_sq = k * k + gap_term + np.sqrt(gap_term ** 2 + 4 * mu * mu * k * k)
    lower_sq = k * k * (k * k + 2 * rho * curvature) / upper_sq
    return np.sqrt(lower_sq), np.sqrt(upper_sq)


class Liquid:
    def __init__(self, params):
        self.params = params
        self.baseline = saturation_properties(params)
        self.mass = params.mass_ev
        self.nr = params.xi >= 10
        if self.nr:
            self.a = params.a_tree_ev_m2
            self.b = params.b_eff_ev_m5
            self.n_sat = self.a / (2 * self.b)
            self.binding = self.a * self.n_sat / 2
        else:
            self.n_sat = self.baseline["n_sat_ev3"]
            self.binding = self.baseline["e_bind_ev"]
        self.sigma = self.baseline["sigma_surf_ev3"]
        self.radius = 50 * self.baseline["healing_length_m"] / HBARC_EV_M

    def cold(self, x):
        """Return n, f-Mn, mu-M, P, and spectrum coefficients at x=1 at saturation."""
        n = self.n_sat * x
        if self.nr:
            interaction = n * (-2 * self.a + 6 * self.b * n)
            return (n, n * n * (-self.a + self.b * n), n * (-2 * self.a + 3 * self.b * n),
                    n * n * (-self.a + 2 * self.b * n), (interaction,))
        p = self.params
        rho = self.baseline["rho_sat_ev2"] * x
        shift_sq = rho * (p.c6_ev_m2 * rho - p.lam4_phys)
        mu = math.sqrt(self.mass ** 2 + shift_sq)
        dmu = shift_sq / (mu + self.mass)
        pressure = rho ** 2 * (-p.lam4_phys / 2 + 2 * p.c6_ev_m2 * rho / 3)
        n = 2 * mu * rho
        return (n, n * dmu - pressure, dmu, pressure,
                (rho, mu, 2 * p.c6_ev_m2 * rho - p.lam4_phys))

    def thermal(self, x, temp, order):
        if temp == 0:
            return 0.0, 0.0
        _, _, _, _, coeffs = self.cold(x)
        q, w = momentum_rule(order)
        scale = math.sqrt(temp * (temp + 2 * self.mass))
        k = scale * q
        weights = scale ** 3 * w * q * q / (2 * math.pi ** 2)
        if self.nr:
            eps = k * k / (2 * self.mass)
            interaction = coeffs[0]
            if interaction < 0:
                raise ValueError("Unstable homogeneous liquid spectrum")
            energy = np.sqrt(eps * (eps + 2 * interaction))
            depletion = float(np.dot(weights, (eps + interaction) / energy * bose(energy / temp)))
            modes = (energy,)
        else:
            if coeffs[2] < 0:
                raise ValueError("Unstable homogeneous liquid spectrum")
            modes = relativistic_modes(k, *coeffs)
            rho, mu, curvature = coeffs
            gap_term = rho * curvature + 2 * mu * mu
            split = np.sqrt(gap_term ** 2 + 4 * mu * mu * k * k)
            derivative = 4 * mu * (gap_term + k * k - mu * mu) / split
            lower, upper = modes
            # Thermal charge carried by fluctuations: -partial f_thermal / partial mu at fixed rho.
            charge = ((derivative - 2 * mu) / (2 * lower) * bose(lower / temp)
                      - (derivative + 2 * mu) / (2 * upper) * bose(upper / temp))
            depletion = float(np.dot(weights, charge))
        f_thermal = sum(float(np.dot(weights, np.log(-np.expm1(-energy / temp)))) for energy in modes)
        return temp * f_thermal, depletion

    def state(self, x, temp, order=96):
        n, f_cold, mu, pressure, _ = self.cold(x)
        if temp == 0:
            return {"n": n, "f_excess": f_cold, "mu_shift": mu, "pressure": pressure,
                    "f_thermal": 0.0, "depletion": 0.0}
        f_thermal, depletion = self.thermal(x, temp, order)
        step = min(2e-4, (x - 2 / 3) / 8)
        left, right = x - step, x + step
        f_left = self.thermal(left, temp, order)[0]
        f_right = self.thermal(right, temp, order)[0]
        delta_mu = (f_right - f_left) / (self.cold(right)[0] - self.cold(left)[0])
        return {"n": n, "f_excess": f_cold + f_thermal, "mu_shift": mu + delta_mu,
                "pressure": pressure + n * delta_mu - f_thermal, "f_thermal": f_thermal,
                "depletion": depletion / n}

    def formal_spinodal(self, temp, order=96):
        if temp == 0:
            return 2 / 3

        def slope(x):
            step = min(4e-4, (x - 2 / 3) / 8)
            return (self.state(x + step, temp, order)["pressure"]
                    - self.state(x - step, temp, order)["pressure"]) / (2 * step * self.n_sat * self.binding)

        lower, upper = 2 / 3 + 2e-5, 0.85
        if slope(lower) < 0 < slope(upper):
            return brentq(slope, lower, upper, xtol=1e-10)
        return None

    def capillary_surface(self, temp):
        enthalpy = self.n_sat * (self.mass - self.binding)
        wave_number = (enthalpy * temp ** 2 / self.sigma) ** (1 / 3)
        scale_ratio = wave_number * self.radius / 50
        if scale_ratio > 0.3 or (temp > 0 and wave_number * self.radius < 2):
            return None, scale_ratio
        change = -gamma(4 / 3) * zeta(7 / 3) / (3 * math.pi) * temp * wave_number ** 2
        return float(self.sigma + change), scale_ratio

    def vapor(self, temp, mu_shift, order):
        """Charge density, pressure, and outward particle flux of free vapor."""
        q, w = momentum_rule(order)
        scale = math.sqrt(temp * (temp + 2 * self.mass))
        k = scale * q
        energy = np.hypot(k, self.mass)
        kinetic = k * k / (energy + self.mass)
        particles = (kinetic - mu_shift) / temp
        antiparticles = (energy + self.mass + mu_shift) / temp
        weights = scale ** 3 * w * q * q / (2 * math.pi ** 2)
        occupation = bose(particles)
        n = np.dot(weights, occupation - bose(antiparticles))
        pressure = -temp * np.dot(weights, np.log(-np.expm1(-particles)) + np.log(-np.expm1(-antiparticles)))
        flux = np.dot(weights, occupation * k / energy) / 4
        return float(n), float(pressure), float(flux)

    def coexistence(self, temp, order=96):
        if temp == 0:
            return {**self.state(1, 0), "x_liquid": 1.0, "n_vapor": 0.0, "p_vapor": 0.0}

        def mismatch(x):
            state = self.state(x, temp, order)
            _, p_vapor, _ = self.vapor(temp, min(0.0, state["mu_shift"]), order)
            return (state["pressure"] - p_vapor) / (self.binding * self.n_sat)

        liquid_root = brentq(mismatch, 0.85, 1.15, xtol=2e-13)
        state = self.state(liquid_root, temp, order)
        if state["mu_shift"] >= 0:
            raise ValueError("The coexistence chemical potential leaves the uncondensed vapor branch")
        n, pressure, _ = self.vapor(temp, state["mu_shift"], order)
        return {**state, "x_liquid": liquid_root, "n_vapor": n, "p_vapor": pressure}


def run_thermal(sets):
    rows = []
    summary = {}
    for name, params in sets.items():
        liquid = Liquid(params)
        base = liquid.baseline
        for fraction in np.linspace(0, 1.5, 31):
            temp = fraction * liquid.binding
            state = liquid.coexistence(temp)
            sigma_estimate, capillary_scale = liquid.capillary_surface(temp)
            sigma = liquid.sigma if sigma_estimate is None else sigma_estimate
            kelvin = 2 * sigma / (state["n"] * liquid.radius)
            mu_droplet = state["mu_shift"] + kelvin
            if temp > 0:
                if mu_droplet >= 0:
                    raise ValueError("Finite droplet exceeds the uncondensed vapor branch")
                gas, _, flux = liquid.vapor(temp, mu_droplet, 96)
                k_thermal = math.sqrt(temp * (temp + 2 * liquid.mass))
                a_scattering = params.lam4_phys / (32 * math.pi * liquid.mass)
                cross_section = 8 * math.pi * a_scattering ** 2 / (1 + (k_thermal * a_scattering) ** 2)
                speed = k_thermal / math.hypot(k_thermal, liquid.mass)
                tau_gas_s = 6.582119569e-16 / (gas * cross_section * speed)
                lifetime_s = 6.582119569e-16 * liquid.radius * state["n"] / (3 * flux)
            else:
                gas, flux, tau_gas_s, lifetime_s = 0.0, 0.0, None, None
            rows.append({"set": name, "T_over_binding": float(fraction), "T_K": temp / KB_EV_PER_K,
                         **state, "sigma_capillary_ev3": sigma_estimate, "capillary_k_ell": capillary_scale,
                         "formal_liquid_spinodal_x": liquid.formal_spinodal(temp), "mu_droplet_shift_ev": mu_droplet,
                         "kelvin_vapor_n_ev3": gas, "evap_flux_ev3": flux,
                         "vapor_relaxation_s": tau_gas_s, "vacuum_initial_lifetime_s": lifetime_s})
        fine = liquid.coexistence(liquid.binding, 192)
        coarse = liquid.coexistence(liquid.binding, 96)
        cold = liquid.state(1, 0)
        low = liquid.state(1, 1e-3 * liquid.binding)
        cold_kelvin = 2 * liquid.sigma / (liquid.n_sat * liquid.radius)
        summary[name] = {"eos": "matched_nr" if liquid.nr else "relativistic_gaussian",
                         "task1_T_bec_over_T_evap": base["T_bec_over_T_evap"],
                         "task1_T_bec_K": base["T_bec_K"], "task1_T_evap_K": base["T_evap_K"],
                         "cold_liquid_density_ev3": liquid.n_sat,
                         "cold_spinodal_x": 2 / 3,
                         "formal_spinodal_at_binding": [liquid.formal_spinodal(liquid.binding, order) for order in (96, 192)],
                         "controlled_finite_T_spinodal": None,
                         "coexistence_critical_K": None,
                         "finite_drop_escape_scale_K": (liquid.binding - cold_kelvin) / KB_EV_PER_K,
                         "cold_limit_scaled_error": max(abs(low["mu_shift"] - cold["mu_shift"]) / liquid.binding,
                                                        abs(low["pressure"]) / (liquid.n_sat * liquid.binding)),
                         "quadrature_rel_error_at_binding": abs(coarse["f_thermal"] / fine["f_thermal"] - 1),
                         "max_abs_pressure_matching_residual": max(abs(row["pressure"] - row["p_vapor"])
                            / (liquid.binding * liquid.n_sat) for row in rows if row["set"] == name)}
    return summary, rows
