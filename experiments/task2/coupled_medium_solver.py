"""First-principles coupled Maxwell-phi solver in dispersive/absorptive media.

Conventions (Heaviside-Lorentz natural units hbar = c = 1, harmonic exp(i*(k.x - omega*t))):
  - Macroscopic Maxwell + phi equations for L_int = +g * phi * (E . B):
      curl H - d_t D = +g * (d_t phi * B0 + grad phi x E0)
      curl E + d_t B = 0
      div D          = -g * grad phi . B0
      (d_t^2 - lap + m_phi_eff^2) phi = +g * (E . B0)
  - Primary solver: unconditionally stable 4-component Redheffer S-matrix solver
    on state vector Y = [E_parallel, H_parallel, phi, d_z phi]^T (no exp(+Im(k)*d) overflow).
  - Exact cycle-averaged Poynting + phi energy flux normalization, Brillouin energy
    density (with breakdown diagnostic in lossy metals), and full energy-momentum balance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp

from . import (
    DEFAULT_G_EV_INV,
    DEFAULT_M_PHI_EV,
    HBARC_EV_M,
    LIGHT_SPEED,
    TESLA_EV_SQUARED,
)
from .media_properties import MediumModel, passive_sqrt

Polarization = Literal["TE", "TM"]


@dataclass(frozen=True)
class LayerSpec:
    """Homogeneous stratified layer specification."""

    medium: MediumModel
    thickness_m: float
    b_tesla: float = 0.0
    delta_m_phi_sq_ev2: float = 0.0
    b_vec_tesla: tuple[float, float, float] | None = None
    label: str = ""

    def effective_m_phi_sq(self, m_phi_ev: float = DEFAULT_M_PHI_EV) -> float:
        return float(m_phi_ev**2 + self.delta_m_phi_sq_ev2)

    def resolved_b_vec_ev2(self, polarization: Polarization) -> tuple[float, float, float]:
        if self.b_vec_tesla is not None:
            bx, by, bz = self.b_vec_tesla
            return (
                float(bx * TESLA_EV_SQUARED),
                float(by * TESLA_EV_SQUARED),
                float(bz * TESLA_EV_SQUARED),
            )
        b_ev2 = float(self.b_tesla * TESLA_EV_SQUARED)
        if polarization == "TE":
            return (0.0, b_ev2, 0.0)
        return (b_ev2, 0.0, 0.0)


@dataclass
class DispersionResult:
    """Exact coupled dispersion diagnostics for a homogeneous medium."""

    omega_ev: float
    b_tesla: float
    m_phi_eff_sq_ev2: float
    eps_tilde: complex
    mu_tilde: complex
    n_tilde: complex
    k_gamma_ev: complex
    k_phi_ev: complex
    k_plus_ev: complex
    k_minus_ev: complex
    delta_k_ev: complex
    v_phase_gamma_c: float
    v_group_gamma_c: float
    v_phase_phi_c: float
    v_group_phi_c: float
    v_energy_gamma_c: float | None
    coherence_length_m: float
    gamma_attenuation_length_m: float
    phi_attenuation_length_m: float
    brillouin_valid: bool


def _select_forward_sqrt(k_sq: complex) -> complex:
    """Choose the forward-propagating / forward-decaying root of k^2."""
    r = complex(np.sqrt(complex(k_sq)))
    if r.imag > 1e-15 * max(1.0, abs(r)):
        return r
    if r.imag < -1e-15 * max(1.0, abs(r)):
        return -r
    if r.real < 0.0:
        return -r
    return r


def solve_coupled_dispersion(
    medium: MediumModel,
    omega_ev: float,
    b_tesla: float = 10.0,
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    delta_m_phi_sq_ev2: float = 0.0,
    g_ev_inv: float = DEFAULT_G_EV_INV,
    rel_step: float = 1e-5,
) -> DispersionResult:
    """Solve exact coupled dispersion [n^2 w^2 - k^2][w^2 - k^2 - m_eff^2] = mu*w^2*(g B0)^2."""
    eps = medium.eps_tilde(omega_ev)
    mu = medium.mu_tilde(omega_ev)
    n_tilde = passive_sqrt(eps * mu)
    m_eff_sq = float(m_phi_ev**2 + delta_m_phi_sq_ev2)
    b_ev2 = float(b_tesla * TESLA_EV_SQUARED)
    g_b = g_ev_inv * b_ev2

    k_gamma_sq = (eps * mu) * (omega_ev**2)
    k_phi_sq = (omega_ev**2) - m_eff_sq
    coupling_rhs = mu * (omega_ev**2) * (g_b**2)

    disc = np.sqrt((k_gamma_sq - k_phi_sq) ** 2 + 4.0 * coupling_rhs)
    k_sq_1 = 0.5 * (k_gamma_sq + k_phi_sq + disc)
    k_sq_2 = 0.5 * (k_gamma_sq + k_phi_sq - disc)

    k1 = _select_forward_sqrt(k_sq_1)
    k2 = _select_forward_sqrt(k_sq_2)
    k_gamma = _select_forward_sqrt(k_gamma_sq)
    k_phi = _select_forward_sqrt(k_phi_sq)

    # Assign k_plus to the branch closer to k_gamma, k_minus to the branch closer to k_phi
    if abs(k1 - k_gamma) + abs(k2 - k_phi) <= abs(k2 - k_gamma) + abs(k1 - k_phi):
        k_plus, k_minus = k1, k2
    else:
        k_plus, k_minus = k2, k1

    delta_k = k_plus - k_minus
    disp = medium.dispersive_derivatives(omega_ev, rel_step=rel_step)

    # Uncoupled / coupled velocities
    v_p_gamma = disp["v_phase_over_c"]
    v_g_gamma = disp["v_group_over_c"]
    v_p_phi = float(omega_ev / k_phi.real) if k_phi.real > 0.0 else float("inf")
    v_g_phi = float(k_phi.real / omega_ev) if (k_phi.real > 0.0 and abs(k_phi.imag) < 1e-12 * omega_ev) else 0.0

    # Brillouin energy velocity v_E = S_z / <u_Brillouin> for weakly/moderately dispersive media
    d_w_eps = disp["d_omega_eps_real_domega"]
    d_w_mu = disp["d_omega_mu_real_domega"]
    # For a forward wave with |E|=1, H = k_gamma/(omega*mu)*E
    h_ratio = k_gamma / (omega_ev * mu)
    s_z_unit = 0.5 * complex(np.conj(h_ratio)).real
    u_brillouin_unit = 0.25 * (d_w_eps + d_w_mu * (abs(h_ratio) ** 2))
    brillouin_valid = bool(
        (d_w_eps > 0.0)
        and (d_w_mu > 0.0)
        and (n_tilde.imag < 0.05 * max(n_tilde.real, 1e-12))
        and (u_brillouin_unit > 0.0)
    )
    v_energy = float(s_z_unit / u_brillouin_unit) if (brillouin_valid and u_brillouin_unit > 0.0) else None

    re_dk = abs(delta_k.real)
    coherence_len = float(np.pi * HBARC_EV_M / re_dk) if re_dk > 0.0 else float("inf")
    gamma_atten = float(HBARC_EV_M / (2.0 * k_gamma.imag)) if k_gamma.imag > 0.0 else float("inf")
    phi_atten = float(HBARC_EV_M / (2.0 * k_phi.imag)) if k_phi.imag > 0.0 else float("inf")

    return DispersionResult(
        omega_ev=float(omega_ev),
        b_tesla=float(b_tesla),
        m_phi_eff_sq_ev2=m_eff_sq,
        eps_tilde=eps,
        mu_tilde=mu,
        n_tilde=n_tilde,
        k_gamma_ev=k_gamma,
        k_phi_ev=k_phi,
        k_plus_ev=k_plus,
        k_minus_ev=k_minus,
        delta_k_ev=delta_k,
        v_phase_gamma_c=v_p_gamma,
        v_group_gamma_c=v_g_gamma,
        v_phase_phi_c=v_p_phi,
        v_group_phi_c=v_g_phi,
        v_energy_gamma_c=v_energy,
        coherence_length_m=coherence_len,
        gamma_attenuation_length_m=gamma_atten,
        phi_attenuation_length_m=phi_atten,
        brillouin_valid=brillouin_valid,
    )


def _system_matrix_4x4(
    omega_ev: float,
    eps_tilde: complex,
    mu_tilde: complex,
    m_eff_sq_ev2: float,
    g_ev_inv: float,
    b_vec_ev2: tuple[float, float, float],
    kx_ev: float,
    polarization: Polarization,
) -> np.ndarray:
    """Build 4x4 first-order spatial ODE matrix A such that d_z Y = A Y.

    For TE: Y = [E_y, H_x, phi, d_z phi]^T, coupling via B_0y.
    For TM: Y = [E_x, H_y, phi, d_z phi]^T, coupling via B_0x and B_0z.
    """
    bx, by, bz = b_vec_ev2
    A = np.zeros((4, 4), dtype=np.complex128)
    if polarization == "TE":
        gb = g_ev_inv * by
        A[0, 1] = -1j * omega_ev * mu_tilde
        A[1, 0] = 1j * ((kx_ev**2) / (omega_ev * mu_tilde) - omega_ev * eps_tilde)
        A[1, 2] = -1j * omega_ev * gb
        A[2, 3] = 1.0
        A[3, 0] = -gb
        A[3, 2] = (kx_ev**2) - (omega_ev**2) + m_eff_sq_ev2
    else:
        gbx = g_ev_inv * bx
        gbz = g_ev_inv * bz
        A[0, 1] = 1j * (omega_ev * mu_tilde - (kx_ev**2) / (omega_ev * eps_tilde))
        A[0, 2] = -1j * kx_ev * gbz / eps_tilde
        A[1, 0] = 1j * omega_ev * eps_tilde
        A[1, 2] = 1j * omega_ev * gbx
        A[2, 3] = 1.0
        A[3, 0] = -gbx
        A[3, 1] = kx_ev * gbz / (omega_ev * eps_tilde)
        A[3, 2] = (kx_ev**2) - (omega_ev**2) + m_eff_sq_ev2 + (gbz**2) / eps_tilde
    return A


def compute_state_flux_z(
    y_state: np.ndarray,
    omega_ev: float,
    polarization: Polarization,
) -> tuple[float, float]:
    """Return cycle-averaged (S_EM_z, S_phi_z) in HL natural units [eV^4] for state Y."""
    e_par = complex(y_state[0])
    h_par = complex(y_state[1])
    phi = complex(y_state[2])
    dphi_dz = complex(y_state[3])
    if polarization == "TE":
        # E = E_y y_hat, H = H_x x_hat + ... -> (E x H*)_z = -E_y H_x*
        s_em = -0.5 * (e_par * np.conj(h_par)).real
    else:
        # E = E_x x_hat + ..., H = H_y y_hat -> (E x H*)_z = +E_x H_y*
        s_em = 0.5 * (e_par * np.conj(h_par)).real
    # S_phi_z = <-(d_t phi)(d_z phi)> = 0.5 * Re(i * omega * phi * (d_z phi)*)
    s_phi = 0.5 * (1j * omega_ev * phi * np.conj(dphi_dz)).real
    return float(s_em), float(s_phi)


@dataclass
class LayerModes:
    """Eigenmode basis W and wavenumbers k_z sorted into (+forward, -backward)."""

    A: np.ndarray
    kz_plus: np.ndarray  # shape (2,)
    kz_minus: np.ndarray  # shape (2,)
    W_plus: np.ndarray  # shape (4, 2)
    W_minus: np.ndarray  # shape (4, 2)
    eps_tilde: complex
    mu_tilde: complex
    m_eff_sq_ev2: float
    b_vec_ev2: tuple[float, float, float]
    dkz_plus: complex | None = None  # exact kz_plus[0] - kz_plus[1] without cancellation

    @property
    def W(self) -> np.ndarray:
        return np.hstack((self.W_plus, self.W_minus))


def build_layer_modes(
    layer: LayerSpec,
    omega_ev: float,
    kx_ev: float = 0.0,
    polarization: Polarization = "TE",
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    g_ev_inv: float = DEFAULT_G_EV_INV,
) -> LayerModes:
    """Diagonalize 4x4 spatial operator A with exact degenerate fallback at B0=0."""
    eps = layer.medium.eps_tilde(omega_ev)
    mu = layer.medium.mu_tilde(omega_ev)
    m_eff_sq = layer.effective_m_phi_sq(m_phi_ev)
    b_vec = layer.resolved_b_vec_ev2(polarization)
    A = _system_matrix_4x4(omega_ev, eps, mu, m_eff_sq, g_ev_inv, b_vec, kx_ev, polarization)

    # Exact closed-form Citardauq eigensolver for TE (with B0y) and TM (with B0x, B0z=0).
    # Avoids 1e-7 eigenvector roundoff when Delta_k / k ~ 1e-9 (e.g. vacuum at 1 T).
    use_analytic_quadratic = (polarization == "TE") or (abs(b_vec[2]) == 0.0)

    if use_analytic_quadratic:
        k_gz_sq = eps * mu * (omega_ev**2) - (kx_ev**2)
        k_pz_sq = (omega_ev**2) - (kx_ev**2) - m_eff_sq
        if polarization == "TE":
            gb = g_ev_inv * b_vec[1]
            c_cpl = mu * (omega_ev**2) * (gb**2)
        else:
            gb = g_ev_inv * b_vec[0]
            c_cpl = (k_gz_sq / eps) * (gb**2)

        if abs(gb) == 0.0 or abs(c_cpl) == 0.0:
            kz_g = _select_forward_sqrt(k_gz_sq)
            kz_p = _select_forward_sqrt(k_pz_sq)
            if abs(kz_g) < 1e-18 * omega_ev:
                kz_g = 1e-18 * omega_ev * (1.0 + 1j)
            if abs(kz_p) < 1e-18 * omega_ev:
                kz_p = 1e-18 * omega_ev * (1.0 + 1j)
            if polarization == "TE":
                w_gp = np.array([1.0, -kz_g / (omega_ev * mu), 0.0, 0.0], dtype=np.complex128)
                w_gm = np.array([1.0, +kz_g / (omega_ev * mu), 0.0, 0.0], dtype=np.complex128)
            else:
                norm_scale = max(abs(omega_ev * eps), abs(kz_g), 1e-30)
                e_amp = kz_g / norm_scale
                h_amp = (omega_ev * eps) / norm_scale
                w_gp = np.array([e_amp, h_amp, 0.0, 0.0], dtype=np.complex128)
                w_gm = np.array([e_amp, -h_amp, 0.0, 0.0], dtype=np.complex128)
            w_pp = np.array([0.0, 0.0, 1.0 / omega_ev, 1j * kz_p / omega_ev], dtype=np.complex128)
            w_pm = np.array([0.0, 0.0, 1.0 / omega_ev, -1j * kz_p / omega_ev], dtype=np.complex128)
            dkz_exact = (k_gz_sq - k_pz_sq) / (kz_g + kz_p) if abs(kz_g + kz_p) > 0.0 else (kz_g - kz_p)
            return LayerModes(
                A=A,
                kz_plus=np.array([kz_g, kz_p], dtype=np.complex128),
                kz_minus=np.array([-kz_g, -kz_p], dtype=np.complex128),
                W_plus=np.column_stack((w_gp, w_pp)),
                W_minus=np.column_stack((w_gm, w_pm)),
                eps_tilde=eps,
                mu_tilde=mu,
                m_eff_sq_ev2=m_eff_sq,
                b_vec_ev2=b_vec,
                dkz_plus=dkz_exact,
            )

        delta = k_gz_sq - k_pz_sq
        s_root = complex(np.sqrt(delta**2 + 4.0 * c_cpl))
        # Align sign of s_root with delta so |delta + s_root| >= |delta| (zero cancellation)
        if (np.conj(delta) * s_root).real < 0.0:
            s_root = -s_root
        denom = delta + s_root
        if abs(denom) == 0.0:
            denom = 1e-300 + 0j

        # Mode a (EM-like): kz_a^2 = k_gz^2 + 2*c_cpl/denom; kz_a^2 - k_pz^2 = denom/2
        kz_a_sq = k_gz_sq + 2.0 * c_cpl / denom
        # Mode b (phi-like): kz_b^2 = k_pz^2 - 2*c_cpl/denom; k_gz^2 - kz_b^2 = denom/2
        kz_b_sq = k_pz_sq - 2.0 * c_cpl / denom

        kz_a = _select_forward_sqrt(kz_a_sq)
        kz_b = _select_forward_sqrt(kz_b_sq)

        def _make_mode_a(kz: complex) -> np.ndarray:
            phi_val = 2.0 * gb / denom  # E_par = 1
            if polarization == "TE":
                h_val = -kz / (omega_ev * mu)
            else:
                h_val = (omega_ev * eps * kz) / k_gz_sq if abs(k_gz_sq) > 1e-30 else (omega_ev * eps / kz)
            return np.array([1.0 + 0j, h_val, phi_val, 1j * kz * phi_val], dtype=np.complex128)

        def _make_mode_b(kz: complex) -> np.ndarray:
            phi_val = 1.0 / omega_ev
            if polarization == "TE":
                e_val = -2.0 * mu * omega_ev * gb / denom
                h_val = -kz / (omega_ev * mu) * e_val
            else:
                e_val = -2.0 * k_gz_sq * gb / (eps * omega_ev * denom)
                h_val = (omega_ev * eps * kz) / k_gz_sq * e_val if abs(k_gz_sq) > 1e-30 else (omega_ev * eps / kz * e_val)
            return np.array([e_val, h_val, phi_val, 1j * kz * phi_val], dtype=np.complex128)

        dkz_exact = s_root / (kz_a + kz_b) if abs(kz_a + kz_b) > 0.0 else (kz_a - kz_b)
        return LayerModes(
            A=A,
            kz_plus=np.array([kz_a, kz_b], dtype=np.complex128),
            kz_minus=np.array([-kz_a, -kz_b], dtype=np.complex128),
            W_plus=np.column_stack((_make_mode_a(kz_a), _make_mode_b(kz_b))),
            W_minus=np.column_stack((_make_mode_a(-kz_a), _make_mode_b(-kz_b))),
            eps_tilde=eps,
            mu_tilde=mu,
            m_eff_sq_ev2=m_eff_sq,
            b_vec_ev2=b_vec,
            dkz_plus=dkz_exact,
        )

    # General fallback (TM with B0z != 0): dimensionally balanced eigensolver
    scale_vec = np.array([1.0, 1.0, omega_ev, 1.0], dtype=np.float64)
    A_bal = (scale_vec[:, None] * A) / scale_vec[None, :]
    evals, V_bal = np.linalg.eig(A_bal)
    V = V_bal / scale_vec[:, None]
    kz_all = -1j * evals  # since d_z Y = A Y = i * kz * Y

    # Partition into 2 forward (+) and 2 backward (-) modes using passivity & energy flux
    scores = []
    for idx in range(4):
        kz = complex(kz_all[idx])
        vec = V[:, idx]
        # Normalize vector for numerical conditioning
        nrm = np.linalg.norm(vec * scale_vec)
        if nrm > 0.0:
            vec = vec / nrm
            V[:, idx] = vec
        s_em, s_phi = compute_state_flux_z(vec, omega_ev, polarization)
        s_tot = s_em + s_phi
        im_tol = 1e-13 * max(omega_ev, abs(kz))
        if abs(kz.imag) > im_tol:
            is_fwd = kz.imag > 0.0
            key = (1 if is_fwd else -1, kz.imag, s_tot)
        else:
            is_fwd = s_tot > 0.0 if abs(s_tot) > 1e-20 else (kz.real > 0.0)
            key = (1 if is_fwd else -1, s_tot, kz.real)
        scores.append((key, idx))

    scores.sort(key=lambda item: item[0], reverse=True)
    fwd_idx = [scores[0][1], scores[1][1]]
    bwd_idx = [scores[2][1], scores[3][1]]

    # Order within forward/backward by EM dominance so index 0 is EM-like, index 1 is phi-like
    def _em_weight(i: int) -> float:
        v = V[:, i]
        em_n = abs(v[0]) ** 2 + abs(v[1]) ** 2
        ph_n = (abs(v[2]) * omega_ev) ** 2 + abs(v[3]) ** 2
        return float(em_n / (em_n + ph_n + 1e-300))

    fwd_idx.sort(key=_em_weight, reverse=True)
    bwd_idx.sort(key=_em_weight, reverse=True)

    return LayerModes(
        A=A,
        kz_plus=kz_all[fwd_idx],
        kz_minus=kz_all[bwd_idx],
        W_plus=V[:, fwd_idx],
        W_minus=V[:, bwd_idx],
        eps_tilde=eps,
        mu_tilde=mu,
        m_eff_sq_ev2=m_eff_sq,
        b_vec_ev2=b_vec,
    )


def _interface_smatrix(left: LayerModes, right: LayerModes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 4-component interface S-matrix matching Y_left = Y_right."""
    # [W_L^-  -W_R^+] [c_L^-; c_R^+] = [-W_L^+  W_R^-] [c_L^+; c_R^-]
    L_mat = np.hstack((left.W_minus, -right.W_plus))
    R_mat = np.hstack((-left.W_plus, right.W_minus))
    S = np.linalg.solve(L_mat, R_mat)
    return S[:2, :2], S[:2, 2:], S[2:, :2], S[2:, 2:]


def _redheffer_star(
    Sa: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    Sb: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Redheffer star product combining two 2x2-block scattering matrices."""
    S11a, S12a, S21a, S22a = Sa
    S11b, S12b, S21b, S22b = Sb
    I2 = np.eye(2, dtype=np.complex128)
    D1 = np.linalg.inv(I2 - S11b @ S22a)
    D2 = np.linalg.inv(I2 - S22a @ S11b)
    S11 = S11a + S12a @ D1 @ S11b @ S21a
    S21 = S21b @ D2 @ S21a
    S12 = S12a @ D1 @ S12b
    S22 = S22b + S21b @ D2 @ S22a @ S12b
    return S11, S12, S21, S22


def _layer_prop_factors(modes: LayerModes, dist_nat: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (exp(+i*kz_plus*dist), exp(-i*kz_minus*dist)) without real-phase cancellation or imag pollution."""
    if modes.dkz_plus is not None:
        k0, k1 = modes.kz_plus[0], modes.kz_plus[1]
        # Reduce ONLY the real part with exact dkz_plus.real so large Im(k0) in metals never pollutes Im(k1)
        if abs(modes.dkz_plus.real) < 0.05 * max(abs(k0.real), abs(k1.real), 1e-30):
            k_bar_re = 0.5 * (k0.real + k1.real)
            common_re = (k_bar_re * dist_nat) % (2.0 * np.pi)
            half_diff_re = 0.5 * modes.dkz_plus.real * dist_nat
            re_0 = common_re + half_diff_re
            re_1 = common_re - half_diff_re
        else:
            re_0 = (k0.real * dist_nat) % (2.0 * np.pi)
            re_1 = (k1.real * dist_nat) % (2.0 * np.pi)
        im_0 = max(0.0, float(k0.imag * dist_nat))
        im_1 = max(0.0, float(k1.imag * dist_nat))
        e_p0 = np.exp(-im_0 + 1j * re_0)
        e_p1 = np.exp(-im_1 + 1j * re_1)
        f_plus = np.array([e_p0, e_p1], dtype=np.complex128)
        f_minus = f_plus.copy()
        return f_plus, f_minus
    return np.exp(1j * modes.kz_plus * dist_nat), np.exp(-1j * modes.kz_minus * dist_nat)


def _propagation_smatrix(modes: LayerModes, thickness_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unconditionally stable propagation S-matrix with |exp| <= 1 and cancellation-free beat phase."""
    d_nat = thickness_m / HBARC_EV_M
    f_plus, f_minus = _layer_prop_factors(modes, d_nat)
    Z2 = np.zeros((2, 2), dtype=np.complex128)
    return Z2, np.diag(f_minus), np.diag(f_plus), Z2


@dataclass
class SlabScatteringResult:
    """Full 4-component S-matrix scattering and conservation report."""

    omega_ev: float
    kx_ev: float
    polarization: Polarization
    S11: np.ndarray
    S12: np.ndarray
    S21: np.ndarray
    S22: np.ndarray
    R_gamma_gamma: float
    R_gamma_phi: float
    T_gamma_gamma: float
    T_gamma_phi: float
    absorbed_fraction: float
    energy_flux_residual: float
    momentum_z_residual: float
    momentum_x_residual: float
    bulk_force_z: float
    surface_force_z: float
    magnet_force_z: float
    bulk_force_x: float
    surface_force_x: float
    magnet_force_x: float
    s_in_z: float
    pi_in_zz: float


def _gl_quad_nodes_weights(order: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    # Map [-1, 1] -> [0, 1]
    return 0.5 * (nodes + 1.0), 0.5 * weights


def _evaluate_layer_observables(
    modes: LayerModes,
    c_plus_0: np.ndarray,
    c_minus_d: np.ndarray,
    z_local_nat: float,
    d_nat: float,
    omega_ev: float,
    kx_ev: float,
    polarization: Polarization,
    g_ev_inv: float,
) -> dict[str, float | complex]:
    """Reconstruct full 3D EM+phi fields and force/stress densities inside a layer."""
    # Amplitude at z_local_nat without exponential overflow:
    # c+(z) = exp(+i*kz+*z)*c+(0), c-(z) = exp(-i*kz-*(d-z))*c-(d)
    fp_z, _ = _layer_prop_factors(modes, z_local_nat)
    _, fm_dz = _layer_prop_factors(modes, d_nat - z_local_nat)
    cp_z = fp_z * c_plus_0
    cm_z = fm_dz * c_minus_d
    Y = modes.W_plus @ cp_z + modes.W_minus @ cm_z
    dY_dz = modes.A @ Y

    eps = modes.eps_tilde
    mu = modes.mu_tilde
    bx, by, bz = modes.b_vec_ev2
    phi = complex(Y[2])
    dphi_dz = complex(Y[3])

    if polarization == "TE":
        ey = complex(Y[0])
        hx = complex(Y[1])
        hz = (kx_ev / (omega_ev * mu)) * ey
        ex = 0.0j
        ez = 0.0j
        hy = 0.0j
        dey_dz = complex(dY_dz[0])
        dhx_dz = complex(dY_dz[1])
        dhz_dz = (kx_ev / (omega_ev * mu)) * dey_dz
        dex_dz = 0.0j
        dez_dz = 0.0j
        dhy_dz = 0.0j
    else:
        ex = complex(Y[0])
        hy = complex(Y[1])
        ez = (-kx_ev * hy - omega_ev * g_ev_inv * bz * phi) / (omega_ev * eps)
        ey = 0.0j
        hx = 0.0j
        hz = 0.0j
        dex_dz = complex(dY_dz[0])
        dhy_dz = complex(dY_dz[1])
        dez_dz = (-kx_ev * dhy_dz - omega_ev * g_ev_inv * bz * dphi_dz) / (omega_ev * eps)
        dey_dz = 0.0j
        dhx_dz = 0.0j
        dhz_dz = 0.0j

    bx_w = mu * hx
    by_w = mu * hy
    bz_w = mu * hz
    e_vec = np.array([ex, ey, ez], dtype=np.complex128)
    h_vec = np.array([hx, hy, hz], dtype=np.complex128)
    b_vec = np.array([bx_w, by_w, bz_w], dtype=np.complex128)

    # Energy fluxes
    s_em_z = 0.5 * (ex * np.conj(hy) - ey * np.conj(hx)).real
    s_phi_z = 0.5 * (1j * omega_ev * phi * np.conj(dphi_dz)).real
    q_abs = 0.5 * omega_ev * (
        eps.imag * float(np.sum(np.abs(e_vec) ** 2))
        + mu.imag * float(np.sum(np.abs(h_vec) ** 2))
    )

    # Vacuum-form Maxwell + phi + interaction wave momentum flux tensor Pi_wave
    e2 = float(np.sum(np.abs(e_vec) ** 2))
    b2 = float(np.sum(np.abs(b_vec) ** 2))
    pi_em_zz = 0.25 * (e2 + b2) - 0.5 * (abs(ez) ** 2 + abs(bz_w) ** 2)
    pi_em_zx = -0.5 * (ez * np.conj(ex) + bz_w * np.conj(bx_w)).real

    grad_phi_sq = (kx_ev**2) * (abs(phi) ** 2) + abs(dphi_dz) ** 2
    lag_phi_avg = 0.25 * ((omega_ev**2) * (abs(phi) ** 2) - grad_phi_sq - modes.m_eff_sq_ev2 * (abs(phi) ** 2))
    pi_phi_zz = 0.5 * (abs(dphi_dz) ** 2) + lag_phi_avg
    pi_phi_zx = 0.5 * (dphi_dz * np.conj(1j * kx_ev * phi)).real

    e_dot_b0 = ex * bx + ey * by + ez * bz
    pi_int_zz = 0.5 * (g_ev_inv * phi * np.conj(e_dot_b0) - g_ev_inv * bz * phi * np.conj(ez)).real
    pi_int_zx = -0.5 * (g_ev_inv * bz * phi * np.conj(ex)).real

    pi_zz = float(pi_em_zz + pi_phi_zz + pi_int_zz)
    pi_zx = float(pi_em_zx + pi_phi_zx + pi_int_zx)

    # Bulk medium Lorentz force density f_medium = <rho_mat E + J_mat x B>
    # rho_mat = div E - div D_eff = -((eps - 1)/eps) * (-g * grad phi . B0)
    div_d = -g_ev_inv * (1j * kx_ev * phi * bx + dphi_dz * bz)
    rho_mat = ((1.0 - eps) / eps) * div_d
    # J_mat = -i*omega*(eps - 1)*E + (mu - 1) * curl H
    if polarization == "TE":
        curl_h = np.array([0.0j, dhz_dz - 1j * kx_ev * hz if False else dhz_dz * 0.0, 0.0j])
        # Exact curl H: (curl H)_y = d_z H_x - i k_x H_z = -i omega eps E_y - i omega g phi B_0y
        curl_h_y = dhx_dz - 1j * kx_ev * hz
        j_mat = np.array([0.0j, -1j * omega_ev * (eps - 1.0) * ey + (mu - 1.0) * curl_h_y, 0.0j])
    else:
        curl_h_x = -dhy_dz
        curl_h_z = 1j * kx_ev * hy
        j_mat = np.array(
            [
                -1j * omega_ev * (eps - 1.0) * ex + (mu - 1.0) * curl_h_x,
                0.0j,
                -1j * omega_ev * (eps - 1.0) * ez + (mu - 1.0) * curl_h_z,
            ],
            dtype=np.complex128,
        )
    f_lorentz = 0.5 * np.real(rho_mat * np.conj(e_vec) + np.cross(j_mat, np.conj(b_vec)))

    return {
        "e_vec": e_vec,
        "h_vec": h_vec,
        "b_vec": b_vec,
        "phi": phi,
        "dphi_dz": dphi_dz,
        "s_em_z": float(s_em_z),
        "s_phi_z": float(s_phi_z),
        "q_abs": float(q_abs),
        "pi_zz": pi_zz,
        "pi_zx": pi_zx,
        "pi_int_zz": float(pi_int_zz),
        "pi_int_zx": float(pi_int_zx),
        "f_med_x": float(f_lorentz[0]),
        "f_med_z": float(f_lorentz[2]),
    }


def _integrate_layer_bulk_analytic(
    modes: LayerModes,
    c_plus_0: np.ndarray,
    c_minus_d: np.ndarray,
    d_nat: float,
    omega_ev: float,
    kx_ev: float,
    polarization: Polarization,
    g_ev_inv: float,
) -> tuple[float, float, float]:
    """Exact analytic mode-pair integral of (Q_abs, f_medium_x, f_medium_z) over [0, d_nat]."""
    eps = modes.eps_tilde
    mu = modes.mu_tilde
    bx, by, bz = modes.b_vec_ev2

    # Assemble 4 modes: 0,1 = forward (+), 2,3 = backward (-)
    k_all = np.concatenate((modes.kz_plus, modes.kz_minus))
    W_all = modes.W
    c_all = np.concatenate((c_plus_0, c_minus_d))
    fp, fm = _layer_prop_factors(modes, d_nat)
    p_all = np.concatenate((fp, fm))
    is_fwd = (True, True, False, False)

    # Extract linear modal field vectors for each mode a = 0..3
    e_modes = np.zeros((4, 3), dtype=np.complex128)
    h_modes = np.zeros((4, 3), dtype=np.complex128)
    b_modes = np.zeros((4, 3), dtype=np.complex128)
    rho_modes = np.zeros(4, dtype=np.complex128)
    j_modes = np.zeros((4, 3), dtype=np.complex128)

    for a in range(4):
        Y = W_all[:, a]
        dY = modes.A @ Y
        phi = complex(Y[2])
        dphi_dz = complex(Y[3])
        if polarization == "TE":
            ey = complex(Y[0])
            hx = complex(Y[1])
            hz = (kx_ev / (omega_ev * mu)) * ey
            dhx_dz = complex(dY[1])
            e_vec = np.array([0.0j, ey, 0.0j], dtype=np.complex128)
            h_vec = np.array([hx, 0.0j, hz], dtype=np.complex128)
            curl_h_y = dhx_dz - 1j * kx_ev * hz
            j_vec = np.array([0.0j, -1j * omega_ev * (eps - 1.0) * ey + (mu - 1.0) * curl_h_y, 0.0j])
        else:
            ex = complex(Y[0])
            hy = complex(Y[1])
            ez = (-kx_ev * hy - omega_ev * g_ev_inv * bz * phi) / (omega_ev * eps)
            dhy_dz = complex(dY[1])
            e_vec = np.array([ex, 0.0j, ez], dtype=np.complex128)
            h_vec = np.array([0.0j, hy, 0.0j], dtype=np.complex128)
            curl_h_x = -dhy_dz
            curl_h_z = 1j * kx_ev * hy
            j_vec = np.array(
                [
                    -1j * omega_ev * (eps - 1.0) * ex + (mu - 1.0) * curl_h_x,
                    0.0j,
                    -1j * omega_ev * (eps - 1.0) * ez + (mu - 1.0) * curl_h_z,
                ],
                dtype=np.complex128,
            )
        div_d = -g_ev_inv * (1j * kx_ev * phi * bx + dphi_dz * bz)
        rho_modes[a] = ((1.0 - eps) / eps) * div_d
        e_modes[a] = e_vec
        h_modes[a] = h_vec
        b_modes[a] = mu * h_vec
        j_modes[a] = j_vec

    # Mode-pair overlap matrix I_ab = c_a * conj(c_b) * int_0^d f_a(z) f_b*(z) dz
    I_mat = np.zeros((4, 4), dtype=np.complex128)
    for a in range(4):
        for b in range(4):
            if modes.dkz_plus is not None and ((a == 0 and b == 1) or (a == 1 and b == 0)):
                sign_ab = 1.0 if a == 0 else -1.0
                dk = sign_ab * modes.dkz_plus.real + 1j * (k_all[a].imag + k_all[b].imag)
            elif modes.dkz_plus is not None and ((a == 2 and b == 3) or (a == 3 and b == 2)):
                sign_ab = -1.0 if a == 2 else 1.0
                dk = sign_ab * modes.dkz_plus.real + 1j * (k_all[a].imag + k_all[b].imag)
            else:
                dk = k_all[a] - np.conj(k_all[b])

            arg = dk * d_nat
            if is_fwd[a] and is_fwd[b]:
                if abs(arg) < 1e-6:
                    ov = d_nat * (1.0 + 0.5j * arg - (arg**2) / 6.0 - 1j * (arg**3) / 24.0)
                else:
                    ov = np.expm1(1j * arg) / (1j * dk)
            elif (not is_fwd[a]) and (not is_fwd[b]):
                if abs(arg) < 1e-6:
                    ov = d_nat * (1.0 - 0.5j * arg - (arg**2) / 6.0 + 1j * (arg**3) / 24.0)
                else:
                    ov = np.expm1(-1j * arg) / (-1j * dk)
            elif is_fwd[a] and (not is_fwd[b]):
                if abs(arg) < 1e-6:
                    ov = np.conj(p_all[b]) * d_nat * (1.0 + 0.5j * arg - (arg**2) / 6.0)
                else:
                    ov = (p_all[a] - np.conj(p_all[b])) / (1j * dk)
            else:
                if abs(arg) < 1e-6:
                    ov = p_all[a] * d_nat * (1.0 + 0.5j * arg - (arg**2) / 6.0)
                else:
                    ov = (np.conj(p_all[b]) - p_all[a]) / (1j * dk)

            I_mat[a, b] = c_all[a] * np.conj(c_all[b]) * ov

    e_dot = e_modes @ np.conj(e_modes).T
    h_dot = h_modes @ np.conj(h_modes).T
    q_int = 0.5 * omega_ev * (
        eps.imag * np.sum(I_mat * e_dot).real + mu.imag * np.sum(I_mat * h_dot).real
    )

    fx_int = 0.0
    fz_int = 0.0
    for a in range(4):
        for b in range(4):
            pair = rho_modes[a] * np.conj(e_modes[b]) + np.cross(j_modes[a], np.conj(b_modes[b]))
            term = 0.5 * (I_mat[a, b] * pair)
            fx_int += float(term[0].real)
            fz_int += float(term[2].real)

    return float(q_int), float(fx_int), float(fz_int)


def solve_multilayer_scattering(
    left_port: LayerSpec,
    layers: list[LayerSpec],
    right_port: LayerSpec,
    omega_ev: float,
    kx_ev: float = 0.0,
    polarization: Polarization = "TE",
    incident_channel: Literal["gamma", "phi"] = "gamma",
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    g_ev_inv: float = DEFAULT_G_EV_INV,
    quad_order: int = 32,
) -> SlabScatteringResult:
    """Solve exact 4-component S-matrix scattering and verify energy-momentum conservation."""
    m_left = build_layer_modes(left_port, omega_ev, kx_ev, polarization, m_phi_ev, g_ev_inv)
    m_right = build_layer_modes(right_port, omega_ev, kx_ev, polarization, m_phi_ev, g_ev_inv)
    m_layers = [build_layer_modes(lay, omega_ev, kx_ev, polarization, m_phi_ev, g_ev_inv) for lay in layers]

    n_lay = len(layers)
    # Build sequence of scattering blocks:
    # For N layers, blocks alternate: I(0->1), P(1), I(1->2), P(2), ..., P(N), I(N->N+1)
    all_modes = [m_left] + m_layers + [m_right]
    # Precompute prefix S-matrices from left port up to the start of each layer k (after I_{k-1->k})
    # and suffix S-matrices from the end of each layer k (before I_{k->k+1}) to right port.
    I_mats = [_interface_smatrix(all_modes[i], all_modes[i + 1]) for i in range(n_lay + 1)]
    P_mats = [_propagation_smatrix(m_layers[k], layers[k].thickness_m) for k in range(n_lay)]

    # Prefix before layer k propagation (at z_k^+)
    prefix_before_prop: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    cur = I_mats[0]
    for k in range(n_lay):
        prefix_before_prop.append(cur)
        cur = _redheffer_star(cur, P_mats[k])
        cur = _redheffer_star(cur, I_mats[k + 1])
    S_total = cur

    # Suffix from end of layer k (z_{k+1}^-) to right port
    suffix_after_prop: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [None] * n_lay  # type: ignore
    cur_r = I_mats[n_lay]
    for k in range(n_lay - 1, -1, -1):
        suffix_after_prop[k] = cur_r
        if k > 0:
            cur_r = _redheffer_star(P_mats[k], cur_r)
            cur_r = _redheffer_star(I_mats[k], cur_r)

    S11, S12, S21, S22 = S_total
    # Incident mode in left port (c_left^+ = [1, 0] for gamma, [0, 1] for phi), c_right^- = 0
    c_in = np.array([1.0 + 0j, 0.0j]) if incident_channel == "gamma" else np.array([0.0j, 1.0 + 0j])
    c_left_minus = S11 @ c_in
    c_right_plus = S21 @ c_in

    # Port fluxes
    y_in = m_left.W_plus @ c_in
    s_in_em, s_in_phi = compute_state_flux_z(y_in, omega_ev, polarization)
    s_in = s_in_em + s_in_phi
    if s_in <= 0.0:
        raise ValueError(f"Incident channel {incident_channel} does not carry positive z-flux (s_in={s_in}).")

    # Reflected fluxes (moving in -z, so flux is negative; take -S_z / s_in)
    y_refl_g = m_left.W_minus[:, 0] * c_left_minus[0]
    y_refl_p = m_left.W_minus[:, 1] * c_left_minus[1]
    s_rg_em, s_rg_ph = compute_state_flux_z(y_refl_g, omega_ev, polarization)
    s_rp_em, s_rp_ph = compute_state_flux_z(y_refl_p, omega_ev, polarization)

    y_trans_g = m_right.W_plus[:, 0] * c_right_plus[0]
    y_trans_p = m_right.W_plus[:, 1] * c_right_plus[1]
    s_tg_em, s_tg_ph = compute_state_flux_z(y_trans_g, omega_ev, polarization)
    s_tp_em, s_tp_ph = compute_state_flux_z(y_trans_p, omega_ev, polarization)

    # Note: if left_port or right_port has nonzero B0, modes 0 and 1 can be weakly mixed,
    # so partition total outgoing EM vs phi fluxes directly from total boundary states:
    y_refl_tot = m_left.W_minus @ c_left_minus
    y_trans_tot = m_right.W_plus @ c_right_plus
    s_refl_em, s_refl_phi = compute_state_flux_z(y_refl_tot, omega_ev, polarization)
    s_trans_em, s_trans_phi = compute_state_flux_z(y_trans_tot, omega_ev, polarization)

    R_gg = max(0.0, -s_refl_em / s_in) if abs(s_refl_em) > 0 else 0.0
    R_gp = max(0.0, -s_refl_phi / s_in) if abs(s_refl_phi) > 0 else 0.0
    T_gg = max(0.0, s_trans_em / s_in)
    T_gp = max(0.0, s_trans_phi / s_in)

    # Exact analytic mode-pair integration of bulk absorption and bulk Lorentz force across all layers
    # (eliminates quadrature aliasing over millions of optical wavelengths and hits ~1e-15 precision).
    total_q_abs = 0.0
    total_bulk_fz = 0.0
    total_bulk_fx = 0.0
    # Store boundary field evaluations on left and right side of every layer for interface forces
    layer_edge_states: list[tuple[dict, dict]] = []

    for k in range(n_lay):
        A11, A12, A21, A22 = prefix_before_prop[k]
        B11, B12, B21, B22 = suffix_after_prop[k]
        _, P_minus, P_plus, _ = P_mats[k]
        I2 = np.eye(2, dtype=np.complex128)
        cp_0 = np.linalg.solve(I2 - A22 @ P_minus @ B11 @ P_plus, A21 @ c_in)
        cm_d = B11 @ P_plus @ cp_0

        d_nat = layers[k].thickness_m / HBARC_EV_M
        if d_nat > 0.0:
            q_lay, fx_lay, fz_lay = _integrate_layer_bulk_analytic(
                m_layers[k], cp_0, cm_d, d_nat, omega_ev, kx_ev, polarization, g_ev_inv
            )
            total_q_abs += q_lay
            total_bulk_fx += fx_lay
            total_bulk_fz += fz_lay

        obs_start = _evaluate_layer_observables(
            m_layers[k], cp_0, cm_d, 0.0, d_nat, omega_ev, kx_ev, polarization, g_ev_inv
        )
        obs_end = _evaluate_layer_observables(
            m_layers[k], cp_0, cm_d, d_nat, d_nat, omega_ev, kx_ev, polarization, g_ev_inv
        )
        layer_edge_states.append((obs_start, obs_end))

    # Port edge observables (left_port at z=0^-, right_port at z=L^+)
    obs_left = _evaluate_layer_observables(
        m_left, c_in, c_left_minus, 0.0, 0.0, omega_ev, kx_ev, polarization, g_ev_inv
    )
    obs_right = _evaluate_layer_observables(
        m_right, c_right_plus, np.zeros(2, dtype=np.complex128), 0.0, 0.0, omega_ev, kx_ev, polarization, g_ev_inv
    )

    # Energy flux conservation residual:
    # S_z(L+) - S_z(0-) + int Q_abs dz = 0
    s_left_tot = obs_left["s_em_z"] + obs_left["s_phi_z"]
    s_right_tot = obs_right["s_em_z"] + obs_right["s_phi_z"]
    energy_res = abs((s_right_tot - s_left_tot) + total_q_abs) / s_in

    # Compute independent microscopic surface forces (bound charge/current + magnet surface force)
    interface_pairs: list[tuple[dict, dict, LayerModes, LayerModes]] = []
    if n_lay == 0:
        interface_pairs.append((obs_left, obs_right, m_left, m_right))
    else:
        interface_pairs.append((obs_left, layer_edge_states[0][0], m_left, m_layers[0]))
        for k in range(n_lay - 1):
            interface_pairs.append((layer_edge_states[k][1], layer_edge_states[k + 1][0], m_layers[k], m_layers[k + 1]))
        interface_pairs.append((layer_edge_states[-1][1], obs_right, m_layers[-1], m_right))

    total_surf_fz = 0.0
    total_surf_fx = 0.0
    total_mag_fz = 0.0
    total_mag_fx = 0.0

    for o1, o2, mod1, mod2 in interface_pairs:
        e1, e2 = o1["e_vec"], o2["e_vec"]
        b1, b2 = o1["b_vec"], o2["b_vec"]
        # Surface bound charge sigma_b = -Delta P_z = Delta E_z (since D_z is continuous when B_0z continuous)
        # Wait: if E_z jumps, F_surf_z^(sigma) = sigma_b * avg(E_z) = 0.25*(|E_z2|^2 - |E_z1|^2)
        sigma_b = e2[2] - e1[2]
        e_avg = 0.5 * (e1 + e2)
        # Surface bound current K_b = z_hat x Delta M = z_hat x (Delta B - Delta H) = (-Delta B_y, Delta B_x, 0)
        # since H_parallel is continuous!
        k_b = np.array([-(b2[1] - b1[1]), (b2[0] - b1[0]), 0.0j], dtype=np.complex128)
        b_avg = 0.5 * (b1 + b2)

        f_em_surf = 0.5 * np.real(sigma_b * np.conj(e_avg) + np.cross(k_b, np.conj(b_avg)))
        total_surf_fx += float(f_em_surf[0])
        total_surf_fz += float(f_em_surf[2])

        # Static magnet coil force when B_0 jumps across interface
        total_mag_fz += -(o2["pi_int_zz"] - o1["pi_int_zz"])
        total_mag_fx += -(o2["pi_int_zx"] - o1["pi_int_zx"])

    # Incident momentum flux scale for relative residual normalization
    obs_in_only = _evaluate_layer_observables(
        m_left, c_in, np.zeros(2, dtype=np.complex128), 0.0, 0.0, omega_ev, kx_ev, polarization, g_ev_inv
    )
    pi_scale = max(abs(obs_in_only["pi_zz"]), s_in, 1e-30)

    # Integral momentum conservation:
    # Pi_wave(L+) - Pi_wave(0-) + sum(F_surf + F_mag) + int(f_med) dz = 0
    mom_z_res = abs(
        (obs_right["pi_zz"] - obs_left["pi_zz"]) + total_surf_fz + total_mag_fz + total_bulk_fz
    ) / pi_scale
    mom_x_res = abs(
        (obs_right["pi_zx"] - obs_left["pi_zx"]) + total_surf_fx + total_mag_fx + total_bulk_fx
    ) / pi_scale

    absorbed_frac = float(total_q_abs / s_in)

    return SlabScatteringResult(
        omega_ev=float(omega_ev),
        kx_ev=float(kx_ev),
        polarization=polarization,
        S11=S11,
        S12=S12,
        S21=S21,
        S22=S22,
        R_gamma_gamma=float(R_gg),
        R_gamma_phi=float(R_gp),
        T_gamma_gamma=float(T_gg),
        T_gamma_phi=float(T_gp),
        absorbed_fraction=absorbed_frac,
        energy_flux_residual=float(energy_res),
        momentum_z_residual=float(mom_z_res),
        momentum_x_residual=float(mom_x_res),
        bulk_force_z=float(total_bulk_fz / pi_scale),
        surface_force_z=float(total_surf_fz / pi_scale),
        magnet_force_z=float(total_mag_fz / pi_scale),
        bulk_force_x=float(total_bulk_fx / pi_scale),
        surface_force_x=float(total_surf_fx / pi_scale),
        magnet_force_x=float(total_mag_fx / pi_scale),
        s_in_z=float(s_in),
        pi_in_zz=float(obs_in_only["pi_zz"]),
    )


def solve_two_mode_ode(
    medium: MediumModel,
    length_m: float,
    omega_ev: float,
    b_tesla: float,
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    delta_m_phi_sq_ev2: float = 0.0,
    g_ev_inv: float = DEFAULT_G_EV_INV,
    initial_state: tuple[complex, complex] = (1.0 + 0j, 0.0j),
) -> dict[str, float]:
    """Weak-reflection forward 2-mode ODE cross-check using flux-normalized amplitudes."""
    eps = medium.eps_tilde(omega_ev)
    mu = medium.mu_tilde(omega_ev)
    m_eff_sq = float(m_phi_ev**2 + delta_m_phi_sq_ev2)
    k_gamma_sq = eps * mu * (omega_ev**2)
    k_phi_sq = (omega_ev**2) - m_eff_sq
    k_gamma = _select_forward_sqrt(k_gamma_sq)
    k_phi = _select_forward_sqrt(k_phi_sq)
    b_ev2 = float(b_tesla * TESLA_EV_SQUARED)
    g_b = g_ev_inv * b_ev2
    # Flux-normalized coupling: (g B0 / 2) * sqrt(mu * omega^2 / (k_gamma * k_phi))
    omega_mix = 0.5 * g_b * np.sqrt(mu * (omega_ev**2) / (k_gamma * k_phi))
    # Subtract ONLY the real common wavenumber k_ref = 0.5*(Re(k_gamma) + Re(k_phi))
    # so imaginary damping stays strictly dissipative (-k_im <= 0) on each channel.
    dk_real_exact = (
        (k_gamma_sq.real + k_gamma.imag**2) - (k_phi_sq.real + k_phi.imag**2)
    ) / (k_gamma.real + k_phi.real)
    H_eff = np.array(
        [
            [0.5 * dk_real_exact + 1j * k_gamma.imag, omega_mix],
            [omega_mix, -0.5 * dk_real_exact + 1j * k_phi.imag],
        ],
        dtype=np.complex128,
    )
    length_nat = length_m / HBARC_EV_M

    def rhs(_z: float, state: np.ndarray) -> np.ndarray:
        return 1j * (H_eff @ state)

    sol = solve_ivp(
        rhs,
        (0.0, length_nat),
        np.asarray(initial_state, dtype=np.complex128),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    final = sol.y[:, -1]
    p_gamma = float(abs(final[0]) ** 2)
    p_phi = float(abs(final[1]) ** 2)
    return {
        "T_gamma_gamma": p_gamma,
        "T_gamma_phi": p_phi,
        "absorbed_plus_loss": float(1.0 - p_gamma - p_phi),
    }


def evaluate_medium_slab(
    medium: MediumModel,
    length_m: float,
    omega_ev: float,
    b_tesla: float,
    m_phi_ev: float = DEFAULT_M_PHI_EV,
    delta_m_phi_sq_ev2: float = 0.0,
    g_ev_inv: float = DEFAULT_G_EV_INV,
    matched_ports: bool = False,
) -> SlabScatteringResult:
    """Evaluate exact 4-component S-matrix through a finite slab of given medium.

    If matched_ports=False (physical experiment), ports are Vacuum (B0=0).
    If matched_ports=True (intrinsic bulk propagation without entry/exit Fresnel reflection),
    ports are the same medium with B0=0.
    """
    from .media_properties import make_vacuum

    port_med = medium if matched_ports else make_vacuum()
    left = LayerSpec(medium=port_med, thickness_m=0.0, b_tesla=0.0, delta_m_phi_sq_ev2=delta_m_phi_sq_ev2)
    right = LayerSpec(medium=port_med, thickness_m=0.0, b_tesla=0.0, delta_m_phi_sq_ev2=delta_m_phi_sq_ev2)
    slab = LayerSpec(medium=medium, thickness_m=length_m, b_tesla=b_tesla, delta_m_phi_sq_ev2=delta_m_phi_sq_ev2)
    return solve_multilayer_scattering(
        left,
        [slab],
        right,
        omega_ev=omega_ev,
        kx_ev=0.0,
        polarization="TE",
        incident_channel="gamma",
        m_phi_ev=m_phi_ev,
        g_ev_inv=g_ev_inv,
    )


def verify_vacuum_baseline(
    conversion_json: dict | None = None,
    axion_json: dict | None = None,
) -> dict[str, float | bool]:
    """Cross-check solver against conversion-scales.json (<1e-11) and axion-em-first-study.json."""
    from .media_properties import make_vacuum

    vac = make_vacuum()
    max_err_vs_analytic = 0.0
    max_err_vs_json = 0.0
    max_ode_diff = 0.0
    max_energy_res = 0.0
    max_mom_res = 0.0

    # Test cases matching results/conversion-scales.json
    test_fields = [
        ("1_T", 1.0, 81.07917412905323),
        ("10_T", 10.0, 8.107870515998862),
        ("100_T", 100.0, 0.8107870047038118),
    ]
    for key, b_val, l50_m in test_fields:
        res_4c = evaluate_medium_slab(vac, l50_m, omega_ev=2.0, b_tesla=b_val, matched_ports=False)
        res_ode = solve_two_mode_ode(vac, l50_m, omega_ev=2.0, b_tesla=b_val)

        # Exact dispersion formula for vacuum slab
        disp = solve_coupled_dispersion(vac, omega_ev=2.0, b_tesla=b_val)
        strength = DEFAULT_G_EV_INV * b_val * TESLA_EV_SQUARED
        mismatch = DEFAULT_M_PHI_EV**2 / (2.0 * 2.0)
        delta_osc = np.sqrt(strength**2 + mismatch**2)
        p_analytic = float((strength / delta_osc) ** 2 * np.sin(delta_osc * l50_m / (2.0 * HBARC_EV_M)) ** 2)

        max_err_vs_analytic = max(max_err_vs_analytic, abs(res_4c.T_gamma_phi - p_analytic))
        max_ode_diff = max(max_ode_diff, abs(res_4c.T_gamma_phi - res_ode["T_gamma_phi"]))
        max_energy_res = max(max_energy_res, res_4c.energy_flux_residual)
        max_mom_res = max(max_mom_res, res_4c.momentum_z_residual)
        # Note: conversion-scales.py uses ultrarelativistic mismatch m^2/(2*w) vs exact k_gamma - k_phi
        # Difference is O(m^4/w^3 * L) ~ 1e-17 here, so both agree to < 1e-11!
        max_err_vs_json = max(max_err_vs_json, abs(res_4c.T_gamma_phi - 0.5))
        if conversion_json is not None:
            p_max_json = conversion_json["key_conversion_scales"][key]["max_conversion_fraction"]
            p_max_exact = float((strength / delta_osc) ** 2)
            max_err_vs_json = max(max_err_vs_json, abs(p_max_exact - p_max_json))
        # Also verify coherence length vs exact delta_k
        assert disp.coherence_length_m > 0.0

    # Time-domain periodic box cross-check against results/axion-em-first-study.json
    # Cases: (m=1, g=1, B0=1, k=1) and (m=1, g=0.01, B0=100, k=1), duration=20, initial phi=1e-4 cos(x)
    td_errors = []
    for g_val, b_val, ref_key in [(1.0, 1.0, "magnetic_conversion"), (0.01, 100.0, "weaker_coupling_example")]:
        m_val, k_val, amp = 1.0, 1.0, 1e-4
        gb = g_val * b_val
        # 4-variable linear ODE for Fourier cos(kx) mode: [phi, pi, E, B_tilde]
        # d_t phi = pi, d_t pi = -(k^2+m^2) phi + g B0 E, d_t E = B_tilde - g B0 pi, d_t B_tilde = -k^2 E (or B_amp with k=1)
        A_td = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [-(k_val**2 + m_val**2), 0.0, gb, 0.0],
                [0.0, -gb, 0.0, 1.0],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        # Match axion_em.py cadence=round(0.2/dt) sampling t = 0.0, 0.2, ..., 20.0
        t_eval = np.linspace(0.0, 20.0, 101)
        sol = solve_ivp(lambda _t, y: A_td @ y, (0.0, 20.0), [amp, 0.0, 0.0, 0.0], t_eval=t_eval, method="DOP853", rtol=1e-12, atol=1e-16)
        phi_t, pi_t, e_t, b_t = sol.y
        u_init = 0.5 * ((k_val**2 + m_val**2) * (amp**2))
        u_em = 0.5 * (e_t**2 + b_t**2)
        max_em_frac = float(np.max(u_em) / u_init)
        if axion_json is not None:
            ref_frac = axion_json[ref_key]["max_em_fraction_of_initial_scalar_energy"]
            td_errors.append(abs(max_em_frac - ref_frac))
        else:
            td_errors.append(abs(max_em_frac - 0.9982825094748994))

    return {
        "max_err_vs_analytic": float(max_err_vs_analytic),
        "max_err_vs_conversion_json": float(max_err_vs_json),
        "max_err_vs_2mode_ode": float(max_ode_diff),
        "max_energy_flux_residual": float(max_energy_res),
        "max_momentum_z_residual": float(max_mom_res),
        "max_err_vs_axion_em_td": float(max(td_errors)),
        "passed": bool(
            max_err_vs_analytic < 1e-11
            and max_err_vs_json < 1e-11
            and max_energy_res < 1e-10
            and max_mom_res < 1e-8
            and max(td_errors) < 1e-5
        ),
    }


__all__ = [
    "Polarization",
    "LayerSpec",
    "DispersionResult",
    "LayerModes",
    "SlabScatteringResult",
    "solve_coupled_dispersion",
    "build_layer_modes",
    "compute_state_flux_z",
    "solve_multilayer_scattering",
    "solve_two_mode_ode",
    "evaluate_medium_slab",
    "verify_vacuum_baseline",
]
