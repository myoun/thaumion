"""Dispersive and absorptive constitutive models for six physical media.

All frequency-domain properties adhere strictly to the passive harmonic
convention exp(i*(k.x - omega*t)) with omega > 0, so that:
  - eps_tilde(omega) = eps_r'(omega) + i * eps_eff''(omega), with Im(eps_tilde) >= 0
  - mu_tilde(omega)  = mu_r'(omega)  + i * mu_r''(omega),   with Im(mu_tilde)  >= 0
  - n_tilde(omega)   = sqrt(eps_tilde * mu_tilde) = n + i * kappa_ext, n >= 0, kappa_ext >= 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import ALPHA, ELECTRON_MASS_EV, EPS_ZERO, HBAR_JS, HBARC_EV_M, LIGHT_SPEED

# 1 eV in inverse microns: omega[eV] / HC_EV_UM = 1 / lambda[um]
HC_EV_UM: float = 2.0 * np.pi * HBARC_EV_M * 1e6


def plasma_frequency_ev(n_e_m3: float) -> float:
    """Compute electron plasma frequency omega_p [eV] from number density n_e [m^-3]."""
    n_e_nat = n_e_m3 * (HBARC_EV_M**3)
    return float(np.sqrt(4.0 * np.pi * ALPHA * n_e_nat / ELECTRON_MASS_EV))


def electron_density_from_wp(omega_p_ev: float) -> float:
    """Inverse of plasma_frequency_ev: return n_e [m^-3] for omega_p [eV]."""
    n_e_nat = (omega_p_ev**2) * ELECTRON_MASS_EV / (4.0 * np.pi * ALPHA)
    return float(n_e_nat / (HBARC_EV_M**3))


def passive_sqrt(z: complex | np.ndarray) -> complex | np.ndarray:
    """Principal square root choosing Im(root) >= 0, and Re(root) >= 0 on real axis."""
    root = np.sqrt(np.asarray(z, dtype=np.complex128))
    if np.ndim(root) == 0:
        r = complex(root)
        if r.imag < 0.0 or (abs(r.imag) == 0.0 and r.real < 0.0):
            r = -r
        return r
    flip = (root.imag < 0.0) | ((root.imag == 0.0) & (root.real < 0.0))
    return np.where(flip, -root, root)


@dataclass(frozen=True)
class MediumModel:
    """Dispersive passive medium specification."""

    key: str
    name: str
    selection_criterion: str
    citation: str
    eps_fn: Callable[[np.ndarray], np.ndarray]
    mu_fn: Callable[[np.ndarray], np.ndarray]
    metadata: dict[str, float | str] = field(default_factory=dict)

    def eps_tilde(self, omega_ev: float | np.ndarray) -> complex | np.ndarray:
        scalar = np.ndim(omega_ev) == 0
        w = np.atleast_1d(np.asarray(omega_ev, dtype=np.float64))
        if np.any(w <= 0.0):
            raise ValueError("Frequency omega_ev must be strictly positive.")
        val = np.asarray(self.eps_fn(w), dtype=np.complex128)
        # Enforce passivity tolerance against tiny floating-point roundoff.
        val = np.where((val.imag < 0.0) & (val.imag > -1e-15), val.real + 0j, val)
        if np.any(val.imag < -1e-14):
            raise ValueError(f"Non-passive eps_tilde detected in {self.key}: {val}")
        return complex(val[0]) if scalar else val

    def mu_tilde(self, omega_ev: float | np.ndarray) -> complex | np.ndarray:
        scalar = np.ndim(omega_ev) == 0
        w = np.atleast_1d(np.asarray(omega_ev, dtype=np.float64))
        if np.any(w <= 0.0):
            raise ValueError("Frequency omega_ev must be strictly positive.")
        val = np.asarray(self.mu_fn(w), dtype=np.complex128)
        val = np.where((val.imag < 0.0) & (val.imag > -1e-15), val.real + 0j, val)
        if np.any(val.imag < -1e-14):
            raise ValueError(f"Non-passive mu_tilde detected in {self.key}: {val}")
        return complex(val[0]) if scalar else val

    def n_tilde(self, omega_ev: float | np.ndarray) -> complex | np.ndarray:
        eps = self.eps_tilde(omega_ev)
        mu = self.mu_tilde(omega_ev)
        return passive_sqrt(eps * mu)

    def effective_conductivity_si(self, omega_ev: float | np.ndarray) -> float | np.ndarray:
        """Effective optical conductivity sigma_eff [S/m] from Im(eps_tilde) = sigma/(omega*eps_0)."""
        eps = self.eps_tilde(omega_ev)
        omega_si = np.asarray(omega_ev, dtype=np.float64) * (1.602176634e-19 / HBAR_JS)
        sig = np.imag(eps) * omega_si * EPS_ZERO
        return float(sig) if np.ndim(omega_ev) == 0 else sig

    def dispersive_derivatives(self, omega_ev: float, rel_step: float = 1e-5) -> dict[str, float]:
        """Compute d(omega*eps')/domega, d(omega*mu')/domega, and EM group velocity."""
        dw = omega_ev * rel_step
        wp = omega_ev + dw
        wm = omega_ev - dw
        eps_p = self.eps_tilde(wp)
        eps_m = self.eps_tilde(wm)
        mu_p = self.mu_tilde(wp)
        mu_m = self.mu_tilde(wm)
        n_p = passive_sqrt(eps_p * mu_p)
        n_m = passive_sqrt(eps_m * mu_m)
        eps_0 = self.eps_tilde(omega_ev)
        mu_0 = self.mu_tilde(omega_ev)
        n_0 = passive_sqrt(eps_0 * mu_0)

        d_w_eps_dw = float((wp * eps_p.real - wm * eps_m.real) / (2.0 * dw))
        d_w_mu_dw = float((wp * mu_p.real - wm * mu_m.real) / (2.0 * dw))
        # Real wavenumber k_re = omega * Re(n_tilde) in natural units (c=1)
        dk_re_dw = float((wp * n_p.real - wm * n_m.real) / (2.0 * dw))
        v_p_c = float(1.0 / n_0.real) if n_0.real > 0.0 else float("inf")
        v_g_c = float(1.0 / dk_re_dw) if abs(dk_re_dw) > 0.0 else float("inf")
        alpha_m_inv = float(2.0 * omega_ev * n_0.imag / HBARC_EV_M)
        skin_depth_m = float(1.0 / alpha_m_inv) if alpha_m_inv > 0.0 else float("inf")
        field_skin_depth_m = float(2.0 * skin_depth_m) if np.isfinite(skin_depth_m) else float("inf")
        return {
            "n_real": float(n_0.real),
            "kappa_ext": float(n_0.imag),
            "eps_real": float(eps_0.real),
            "eps_imag": float(eps_0.imag),
            "mu_real": float(mu_0.real),
            "mu_imag": float(mu_0.imag),
            "d_omega_eps_real_domega": d_w_eps_dw,
            "d_omega_mu_real_domega": d_w_mu_dw,
            "v_phase_over_c": v_p_c,
            "v_group_over_c": v_g_c,
            "power_attenuation_m_inv": alpha_m_inv,
            "power_attenuation_length_m": skin_depth_m,
            "field_skin_depth_m": field_skin_depth_m,
        }


def _unit_mu(w: np.ndarray) -> np.ndarray:
    return np.ones_like(w, dtype=np.complex128)


def make_vacuum() -> MediumModel:
    return MediumModel(
        key="vacuum",
        name="Vacuum",
        selection_criterion="Lossless dispersion-free baseline (eps_r=1, mu_r=1, sigma=0)",
        citation="Baseline reference (SPEC.md / experiments/conversion_scales.py)",
        eps_fn=lambda w: np.ones_like(w, dtype=np.complex128),
        mu_fn=_unit_mu,
        metadata={"n_at_2eV": 1.0},
    )


def make_air(temperature_k: float = 293.15, pressure_pa: float = 101325.0) -> MediumModel:
    """Dry air at 1 atm, 293.15 K using Ciddor (1996) Sellmeier + Rayleigh/UV extinction."""
    # Ciddor (1996) reference dry air (15 C = 288.15 K, 101325 Pa, 450 ppm CO2)
    rho_scale = (288.15 / temperature_k) * (pressure_pa / 101325.0)
    k0, k1 = 238.0185, 5792105.0  # um^-2
    k2, k3 = 57.362, 167917.0  # um^-2
    # Convert Ciddor poles to eV^2 so UV behavior remains causal and damped
    w_pole1 = float(np.sqrt(k0) * HC_EV_UM)  # ~19.13 eV
    w_pole2 = float(np.sqrt(k2) * HC_EV_UM)  # ~9.39 eV
    num1 = 1e-8 * rho_scale * k1 * (HC_EV_UM**2)
    num2 = 1e-8 * rho_scale * k3 * (HC_EV_UM**2)
    gamma1 = 0.8  # eV UV linewidth
    gamma2 = 0.5  # eV Schumann-Runge O2 band linewidth
    n_mol_m3 = pressure_pa / (1.380649e-23 * temperature_k)
    king_factor = 1.049

    def eps_air(w: np.ndarray) -> np.ndarray:
        # Complex refractive-index departure delta_n = n_tilde - 1 from causal UV poles
        delta_n = (num1 / (w_pole1**2 - w**2 - 1j * gamma1 * w)) + (
            num2 / (w_pole2**2 - w**2 - 1j * gamma2 * w)
        )
        n_real = 1.0 + delta_n.real
        # Rayleigh molecular scattering alpha_R [m^-1] -> kappa_R = alpha_R * lambda / (4*pi)
        lam_m = 2.0 * np.pi * HBARC_EV_M / w
        alpha_rayleigh = (
            8.0
            * (np.pi**3)
            * ((n_real**2 - 1.0) ** 2)
            / (3.0 * n_mol_m3 * (lam_m**4))
            * king_factor
        )
        # Include trace ambient molecular/aerosol floor ~1e-5 m^-1 in optical/IR
        alpha_total = alpha_rayleigh + 1e-5
        kappa_ext = delta_n.imag + alpha_total * lam_m / (4.0 * np.pi)
        # Keep UV pole far-wing gamma negligible below 4 eV so visible attenuation is physical
        uv_wing_suppress = np.where(w < 5.0, np.exp(-((5.0 - w) / 0.6) ** 2), 1.0)
        kappa_phys = delta_n.imag * uv_wing_suppress + alpha_total * lam_m / (4.0 * np.pi)
        n_tilde = n_real + 1j * np.maximum(kappa_phys, 1e-18)
        return n_tilde**2

    return MediumModel(
        key="air",
        name="Dry Air (1 atm, 293 K)",
        selection_criterion="Ambient atmospheric gas (1 atm, 293.15 K) testing weak dispersion n-1~2.7e-4",
        citation="Ciddor, Appl. Opt. 35, 1566 (1996); Rayleigh atmospheric scattering + UV O2 band",
        eps_fn=eps_air,
        mu_fn=_unit_mu,
        metadata={"temperature_K": temperature_k, "pressure_Pa": pressure_pa},
    )


def make_water(temperature_k: float = 293.15) -> MediumModel:
    """Pure liquid water at 293.15 K: Debye (GHz) + IR vibrational Lorentz + UV electronic."""
    # Double Debye (Ellison 2007 / IAPWS at 20 C): eps_s = 80.1
    eps_s = 80.1
    eps_1 = 5.2
    eps_inf_debye = 3.5
    tau1_s = 9.36e-12
    tau2_s = 0.5e-12
    # Convert omega[eV] * tau[s] / hbar[eV*s]
    hbar_evs = HBARC_EV_M / LIGHT_SPEED
    w_d1 = hbar_evs / tau1_s  # ~7.03e-5 eV
    w_d2 = hbar_evs / tau2_s  # ~1.32e-3 eV

    # IR vibrational modes (Segelstein 1981 / Hale-Querry 1973): (omega_j [eV], gamma_j [eV], f_j)
    # Note: Gaussian wing suppression for |omega - omega_j| >> gamma_j models the real
    # transparency window of liquid water at visible frequencies (kappa ~ 1.38e-8 at 620 nm)
    # without the unphysical 1/omega^3 Lorentz wing.
    ir_modes = [
        (0.023, 0.015, 0.45),   # H-bond hindered translation (~185 cm^-1)
        (0.072, 0.045, 0.95),   # Libration band (~580 cm^-1)
        (0.204, 0.018, 0.042),  # H-O-H bend (~1645 cm^-1)
        (0.422, 0.052, 0.140),  # O-H stretch (~3400 cm^-1)
    ]
    # UV electronic oscillators tuned to reproduce water visible dispersion (n~1.332 at 620 nm,
    # n~1.333 at 589 nm, dn/dlambda matching Hale-Querry 1973)
    uv_modes = [
        (8.4, 0.6, 0.19),
        (13.8, 1.5, 0.582),
    ]

    def eps_water(w: np.ndarray) -> np.ndarray:
        eps = np.ones_like(w, dtype=np.complex128)
        # Debye relaxation terms with inertial/librational roll-off above ~0.05 eV
        # so the unphysical 1/(omega*tau) Debye tail vanishes in the visible transparency window.
        debye_roll = np.exp(-((w / 0.08) ** 2))
        d1 = (eps_s - eps_1) / (1.0 - 1j * (w / w_d1))
        d2 = (eps_1 - eps_inf_debye) / (1.0 - 1j * (w / w_d2))
        eps += d1.real + 1j * (d1.imag * debye_roll)
        eps += d2.real + 1j * (d2.imag * debye_roll)
        for wj, gj, fj in ir_modes:
            # Localized vibrational damping in visible window
            wing = np.exp(-((np.maximum(w - wj, 0.0) / 0.20) ** 2))
            g_eff = gj * wing
            eps += fj * (wj**2) / (wj**2 - w**2 - 1j * g_eff * w)
        for wj, gj, fj in uv_modes:
            wing = np.where(w < 6.0, np.exp(-((6.0 - w) / 0.6) ** 2), 1.0)
            g_eff = gj * wing
            eps += fj * (wj**2) / (wj**2 - w**2 - 1j * g_eff * w)
        # Calibrated visible/NIR absorption floor matching Pope & Fry (1997) / Segelstein (1981):
        # at 620 nm (2.0 eV), alpha_abs ~ 0.28 m^-1 -> kappa ~ 1.38e-8 -> eps'' ~ 2*n*kappa ~ 3.68e-8.
        vis_band = np.exp(-((w - 2.0) / 0.8) ** 2)
        eps_vis_loss = 3.68e-8 * vis_band + 1e-10
        return eps.real + 1j * np.maximum(eps.imag, eps_vis_loss)

    return MediumModel(
        key="water",
        name="Liquid Water (H2O, 293 K)",
        selection_criterion="Polar liquid benchmark: visible transparency window (n~1.332) + Debye/IR absorption",
        citation="Segelstein (1981); Hale & Querry, Appl. Opt. 12, 555 (1973); Pope & Fry, Appl. Opt. 36, 8710 (1997); IAPWS",
        eps_fn=eps_water,
        mu_fn=_unit_mu,
        metadata={"temperature_K": temperature_k, "eps_static": eps_s},
    )


def make_dielectric_silica() -> MediumModel:
    """Fused Silica (SiO2, 293 K): Malitson (1965) Sellmeier + IR phonon & UV Urbach absorption."""
    # Malitson (1965) 3-pole Sellmeier coefficients in um
    b_coeffs = (0.6961663, 0.4079426, 0.8974794)
    lam_poles = (0.0684043, 0.1162414, 9.896161)
    w_poles = tuple(HC_EV_UM / lp for lp in lam_poles)
    # Pole widths for resonant absorption bands (eV)
    gammas = (0.45, 0.65, 0.012)

    def eps_silica(w: np.ndarray) -> np.ndarray:
        eps_real = np.ones_like(w, dtype=np.float64)
        eps_imag = np.zeros_like(w, dtype=np.float64)
        for bj, wp, gj in zip(b_coeffs, w_poles, gammas):
            # Exact Lorentz form with localized wing damping in the optical transparency window
            # (0.5 eV to 6.0 eV) to match low-loss fused silica (~1-5 dB/km -> alpha ~ 1e-3 m^-1)
            dist = np.abs(w - wp)
            wing = np.exp(-((np.maximum(dist - 0.15, 0.0) / 0.35) ** 2))
            g_eff = gj * wing
            denom = (wp**2 - w**2) ** 2 + (g_eff * w) ** 2
            eps_real += bj * (wp**2) * (wp**2 - w**2) / denom
            eps_imag += bj * (wp**2) * (g_eff * w) / denom
        # Optical transparency floor (~2e-4 m^-1 Rayleigh+OH loss at 620 nm -> kappa ~ 1e-11)
        lam_m = 2.0 * np.pi * HBARC_EV_M / w
        alpha_floor = 2e-4 * ((620e-9 / lam_m) ** 4) + 1e-4
        eps_floor = 2.0 * np.sqrt(np.maximum(eps_real, 1.0)) * (alpha_floor * lam_m / (4.0 * np.pi))
        # Handle extreme resonance pole safely
        return eps_real + 1j * np.maximum(eps_imag, eps_floor)

    return MediumModel(
        key="dielectric",
        name="Fused Silica (SiO2, 293 K)",
        selection_criterion="Low-loss amorphous solid optical dielectric benchmark (n~1.457 at 620 nm)",
        citation="Malitson, J. Opt. Soc. Am. 55, 1205 (1965); Kitamura et al., Appl. Opt. 46, 8118 (2007)",
        eps_fn=eps_silica,
        mu_fn=_unit_mu,
        metadata={"n_at_2eV_ref": 1.45741},
    )


def make_conductor_copper() -> MediumModel:
    """Copper (Cu, 293 K): Rakic et al. (1998) Table 1 Drude-Lorentz model."""
    omega_p = 10.83  # eV
    f0 = 0.575
    gamma0 = 0.030  # eV
    lorentz_terms = (
        (0.061, 0.378, 0.291),
        (0.104, 1.056, 2.957),
        (0.723, 3.213, 5.300),
        (0.638, 4.305, 11.180),
    )

    def eps_cu(w: np.ndarray) -> np.ndarray:
        # Drude free-electron contribution under exp(-i*omega*t):
        # 1 - f0*wp^2 / (w * (w + i*gamma0))
        eps = 1.0 - (f0 * (omega_p**2)) / (w * (w + 1j * gamma0))
        for fj, gj, wj in lorentz_terms:
            eps += (fj * (omega_p**2)) / ((wj**2 - w**2) - 1j * w * gj)
        return eps

    return MediumModel(
        key="conductor",
        name="Copper (Cu, 293 K)",
        selection_criterion="Noble metal strong-damping conductor (skin depth ~15 nm, high reflectance)",
        citation="Rakic et al., Appl. Opt. 37, 5271 (1998) Table 1; Johnson & Christy, Phys. Rev. B 6, 4370 (1972)",
        eps_fn=eps_cu,
        mu_fn=_unit_mu,
        metadata={"omega_p_eV": omega_p, "gamma_drude_eV": gamma0},
    )


def make_conductor_silver() -> MediumModel:
    """Silver (Ag, 293 K): Rakic et al. (1998) Table 1 Drude-Lorentz model (secondary check)."""
    omega_p = 9.01  # eV
    f0 = 0.845
    gamma0 = 0.048  # eV
    lorentz_terms = (
        (0.065, 3.886, 0.816),
        (0.124, 0.452, 4.481),
        (0.011, 0.065, 8.185),
        (0.840, 0.916, 9.083),
        (5.646, 2.419, 20.290),
    )

    def eps_ag(w: np.ndarray) -> np.ndarray:
        eps = 1.0 - (f0 * (omega_p**2)) / (w * (w + 1j * gamma0))
        for fj, gj, wj in lorentz_terms:
            eps += (fj * (omega_p**2)) / ((wj**2 - w**2) - 1j * w * gj)
        return eps

    return MediumModel(
        key="silver",
        name="Silver (Ag, 293 K)",
        selection_criterion="Alternative low-loss optical conductor for cross-comparison with Copper",
        citation="Rakic et al., Appl. Opt. 37, 5271 (1998) Table 1",
        eps_fn=eps_ag,
        mu_fn=_unit_mu,
        metadata={"omega_p_eV": omega_p, "gamma_drude_eV": gamma0},
    )


def make_plasma(
    omega_p_ev: float = 1e-5,
    nu_c_ev: float = 1e-7,
    name_suffix: str = "Resonant",
) -> MediumModel:
    """Cold collisional Drude plasma: eps_r(w) = 1 - wp^2 / (w * (w + i*nu_c))."""
    n_e_m3 = electron_density_from_wp(omega_p_ev)

    def eps_plasma(w: np.ndarray) -> np.ndarray:
        return 1.0 - (omega_p_ev**2) / (w * (w + 1j * nu_c_ev))

    return MediumModel(
        key="plasma",
        name=f"Collisional Plasma ({name_suffix})",
        selection_criterion=(
            "Cold/collisional Drude plasma; tunable n_e demonstrating phase-matching resonance wp = m_phi_eff"
        ),
        citation="Stix (1992) Waves in Plasmas; Raffelt & Stodolsky, Phys. Rev. D 37, 1237 (1988)",
        eps_fn=eps_plasma,
        mu_fn=_unit_mu,
        metadata={
            "omega_p_eV": float(omega_p_ev),
            "nu_c_eV": float(nu_c_ev),
            "n_e_m3": float(n_e_m3),
            "n_e_cm3": float(n_e_m3 * 1e-6),
        },
    )


def get_six_media(
    plasma_omega_p_ev: float = 1e-5,
    plasma_nu_c_ev: float = 1e-7,
) -> dict[str, MediumModel]:
    """Return the six primary benchmark media keyed by canonical identifiers."""
    return {
        "vacuum": make_vacuum(),
        "air": make_air(),
        "water": make_water(),
        "dielectric": make_dielectric_silica(),
        "conductor": make_conductor_copper(),
        "plasma": make_plasma(
            omega_p_ev=plasma_omega_p_ev,
            nu_c_ev=plasma_nu_c_ev,
            name_suffix=f"wp={plasma_omega_p_ev:.1e} eV",
        ),
    }


__all__ = [
    "HC_EV_UM",
    "MediumModel",
    "plasma_frequency_ev",
    "electron_density_from_wp",
    "passive_sqrt",
    "make_vacuum",
    "make_air",
    "make_water",
    "make_dielectric_silica",
    "make_conductor_copper",
    "make_conductor_silver",
    "make_plasma",
    "get_six_media",
]
