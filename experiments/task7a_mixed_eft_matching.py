"""Task 7A: matter/antimatter (mana/anti-mana) microscopic matching for Model A.

First-principles verification of
  1. 2->2 tree channels, detailed balance and scattering-length normalisation,
  2. the O(n^3) non-relativistic matching of the relativistic mixed (psi, anti-psi)
     condensate (exact action-variable quadrature, multi-harmonic balance, RK/symplectic
     integration, exact Lie-series normal form, adiabatic invariance),
  3. the competing 4->2 inelastic channels and a one-loop Coleman-Weinberg audit of Sets A-E.

Lagrangian (hbar = c = 1, metric (+,-,-,-)):
  L = |d psi|^2 - M^2|psi|^2 + (lam4/2)|psi|^4 - (c6/3)|psi|^6 - (kappa/2) phi^2 |psi|^2 ,
  c6 = lam6 / Lambda^2,   xi = c6 M^2 / lam4^2 .

Run:  python experiments/task7a_mixed_eft_matching.py
Set E below is a preliminary, unadopted comparison sample; Sets A-D are read from results/task1.
"""

import csv
import hashlib
import itertools
import json
import math
import platform
import warnings
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from numpy.polynomial.legendre import leggauss  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import brentq, minimize_scalar  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "task7a"
FIGURE_DIR = ROOT / "results" / "figures" / "task7a"
HBAR_EV_S = 6.582119569e-16
M_PHI_EV = 1.0e-5
FIGURE_NAMES = (
    "mixed_eft_phase_ratios_vs_xi.png",
    "harmonic_balance_o_n3_matching.png",
    "cw_1loop_audit_sets_a_to_e.png",
)

# ----------------------------------------------------------------------------------------
# Parameter sets
# ----------------------------------------------------------------------------------------


def make_set(label, name, mass, lam4, lam6, cutoff, kappa, status):
    c6 = lam6 / cutoff ** 2
    return {
        "label": label, "name": name, "M": float(mass), "lam4": float(lam4), "lam6": float(lam6),
        "Lambda": float(cutoff), "kappa": float(kappa), "status": status,
        "c6": c6, "xi": c6 * mass ** 2 / lam4 ** 2, "rho_sat": 0.75 * lam4 / c6,
    }


def load_sets():
    """Sets A-D are read-only from results/task1/representative_sets.csv; Set E is local."""
    path = ROOT / "results" / "task1" / "representative_sets.csv"
    sets = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row, label in zip(csv.DictReader(handle), "ABCD"):
            item = make_set(label, row["name"], float(row["M_eV"]), float(row["lam4_phys"]), float(row["lam6"]),
                            float(row["Lambda_eV"]), float(row["kappa"]), "adopted_task1")
            assert abs(item["xi"] / float(row["xi"]) - 1.0) < 1e-12, (label, item["xi"], row["xi"])
            expect = float(row["rho_sat_over_Lambda2"]) * item["Lambda"] ** 2
            assert abs(item["rho_sat"] / expect - 1.0) < 1e-12
            sets[label] = item
    set_e = make_set("E", "Set_E_preliminary_unadopted", 1.0, 1e-10, 9e-10, 3e4, 1e-9, "preliminary_unadopted")
    assert abs(set_e["c6"] / 1e-18 - 1.0) < 1e-12
    assert abs(set_e["xi"] / 100.0 - 1.0) < 1e-12
    assert abs(set_e["rho_sat"] / 7.5e7 - 1.0) < 1e-12
    assert abs(set_e["rho_sat"] / set_e["Lambda"] ** 2 - 1.0 / 12.0) < 1e-12
    assert abs(set_e["kappa"] * set_e["rho_sat"] - 0.075) < 1e-12
    assert abs(set_e["kappa"] * set_e["rho_sat"] / M_PHI_EV ** 2 / 7.5e8 - 1.0) < 1e-12
    sets["E"] = set_e
    return sets


# ----------------------------------------------------------------------------------------
# Item 1: 2 -> 2 channels
# ----------------------------------------------------------------------------------------


def wick_contact(coeff, fields, legs):
    """Tree amplitude of a contact term L_int = -coeff * psi^p psibar^q phi^r: M = -coeff * p! q! r!.

    fields = (p, q, r); legs = (psi-field legs, psibar-field legs, phi legs) of the external states.
    An incoming particle is annihilated by psi, an incoming antiparticle by psibar; an outgoing
    particle is created by psibar and an outgoing antiparticle by psi.  The number of Wick pairings
    is p! q! r!.
    """
    if tuple(fields) != tuple(legs):
        return 0.0
    return -coeff * math.factorial(fields[0]) * math.factorial(fields[1]) * math.factorial(fields[2])


def legs_of(incoming, outgoing):
    """Count (psi, psibar, phi) field legs; states are 'p' (particle), 'a' (antiparticle), 'phi'."""
    psi = sum(1 for s in incoming if s == "p") + sum(1 for s in outgoing if s == "a")
    psibar = sum(1 for s in incoming if s == "a") + sum(1 for s in outgoing if s == "p")
    phi = sum(1 for s in list(incoming) + list(outgoing) if s == "phi")
    return psi, psibar, phi


def o2_amplitude(lam4, in1, in2, out1, out2):
    """Cross-check with real components (psi=(chi1+i chi2)/sqrt2): L4=(lam4/8)(chi.chi)^2 gives
    M_ab,cd = lam4 (d_ab d_cd + d_ac d_bd + d_ad d_bc), contracted with circular polarisation vectors."""
    pol = {"p": np.array([1.0, -1.0j]) / math.sqrt(2.0), "a": np.array([1.0, 1.0j]) / math.sqrt(2.0)}
    a, b = pol[in1], pol[in2]
    c, d = np.conj(pol[out1]), np.conj(pol[out2])
    s_term = np.dot(a, b) * np.dot(c, d)
    t_term = np.dot(a, c) * np.dot(b, d)
    u_term = np.dot(a, d) * np.dot(b, c)
    return [complex(lam4 * v).real for v in (s_term + t_term + u_term, s_term, t_term, u_term)]


GL_X, GL_W = leggauss(64)


def momentum(s, m1, m2):
    lam = (s - (m1 + m2) ** 2) * (s - (m1 - m2) ** 2)
    return math.sqrt(max(lam, 0.0)) / (2.0 * math.sqrt(s))


def sigma_2to2(amp2, s, masses_in, masses_out, identical_final):
    """sigma = S_f * int dOmega |M|^2 p_f / (64 pi^2 s p_i); amp2(cos_theta) may depend on the angle."""
    p_i, p_f = momentum(s, *masses_in), momentum(s, *masses_out)
    if p_f == 0.0 or p_i == 0.0:
        return 0.0
    angular = float(np.sum(GL_W * np.array([amp2(c) for c in GL_X]))) * 2.0 * math.pi
    sigma = angular * p_f / (64.0 * math.pi ** 2 * s * p_i)
    return sigma * (0.5 if identical_final else 1.0)


def audit_two_to_two(sets):
    lam4_probe, kappa_probe, mass = 0.37, 0.011, 1.0
    channels = {
        "psi_psi_to_psi_psi": (("p", "p"), ("p", "p")),
        "psi_psibar_to_psi_psibar": (("p", "a"), ("p", "a")),
        "phi_phi_to_psi_psibar": (("phi", "phi"), ("p", "a")),
        "psi_psibar_to_phi_phi": (("p", "a"), ("phi", "phi")),
        "psi_phi_to_psi_phi": (("p", "phi"), ("p", "phi")),
    }
    amps = {}
    for name, (inc, out) in channels.items():
        legs = legs_of(inc, out)
        if legs[2] == 0:
            amp, kind = wick_contact(-lam4_probe / 2.0, (2, 2, 0), legs), "lam4"      # L = +(lam4/2)|psi|^4
        else:
            amp, kind = wick_contact(kappa_probe / 2.0, (1, 1, 2), legs), "kappa"     # L = -(kappa/2) phi^2 |psi|^2
        amps[name] = {"legs": list(legs), "M": float(amp), "coupling": kind}
    assert amps["psi_psi_to_psi_psi"]["M"] == 2.0 * lam4_probe
    assert amps["psi_psibar_to_psi_psibar"]["M"] == 2.0 * lam4_probe
    for name in ("phi_phi_to_psi_psibar", "psi_psibar_to_phi_phi", "psi_phi_to_psi_phi"):
        assert abs(abs(amps[name]["M"]) - kappa_probe) < 1e-15

    o2_pp = o2_amplitude(lam4_probe, "p", "p", "p", "p")
    o2_pa = o2_amplitude(lam4_probe, "p", "a", "p", "a")
    assert abs(o2_pp[0] - 2 * lam4_probe) < 1e-14 and abs(o2_pp[1]) < 1e-14
    assert abs(o2_pa[0] - 2 * lam4_probe) < 1e-14
    assert abs(o2_pa[1] - lam4_probe) < 1e-14 and abs(o2_pa[2] - lam4_probe) < 1e-14 and abs(o2_pa[3]) < 1e-14

    m_phi = M_PHI_EV
    max_rel = 0.0
    for item in sets.values():
        mass_s = item["M"]
        for s in np.linspace(4.01, 100.0, 400) * mass_s ** 2:
            sig_fwd = sigma_2to2(lambda c: amps["phi_phi_to_psi_psibar"]["M"] ** 2, s, (m_phi, m_phi), (mass_s, mass_s), False)
            sig_bwd = sigma_2to2(lambda c: amps["psi_psibar_to_phi_phi"]["M"] ** 2, s, (mass_s, mass_s), (m_phi, m_phi), True)
            expect = 2.0 * (s - 4 * mass_s ** 2) / (s - 4 * m_phi ** 2)
            max_rel = max(max_rel, abs(sig_fwd / sig_bwd / expect - 1.0))
    assert max_rel < 1e-12, max_rel

    # psi phi -> psi phi: elastic contact, sigma = kappa^2/(16 pi s)
    s_probe = 7.3 * mass ** 2
    sig_pphi = sigma_2to2(lambda c: amps["psi_phi_to_psi_phi"]["M"] ** 2, s_probe, (mass, m_phi), (mass, m_phi), False)
    assert abs(sig_pphi / (kappa_probe ** 2 / (16 * math.pi * s_probe)) - 1.0) < 1e-12

    s_thr = 4.0 * mass ** 2 * (1.0 + 1e-12)
    sig_pp = sigma_2to2(lambda c: amps["psi_psi_to_psi_psi"]["M"] ** 2, s_thr, (mass, mass), (mass, mass), True)
    sig_pa = sigma_2to2(lambda c: amps["psi_psibar_to_psi_psibar"]["M"] ** 2, s_thr, (mass, mass), (mass, mass), False)
    a_pp = lam4_probe / (16 * math.pi * mass)
    a_pa = lam4_probe / (8 * math.pi * mass)
    err_pp = abs(sig_pp / (8 * math.pi * a_pp ** 2) - 1.0)
    err_pa = abs(sig_pa / (4 * math.pi * a_pa ** 2) - 1.0)
    assert err_pp < 1e-10 and err_pa < 1e-10, (err_pp, err_pa)
    assert abs(sig_pp / (lam4_probe ** 2 / (32 * math.pi * mass ** 2)) - 1) < 1e-10
    assert abs(sig_pa / (lam4_probe ** 2 / (16 * math.pi * mass ** 2)) - 1) < 1e-10
    sig_s = [sigma_2to2(lambda c: (2 * lam4_probe) ** 2, sv * mass ** 2, (mass, mass), (mass, mass), False) * sv
             for sv in (4.5, 9.0, 30.0)]
    assert max(abs(x / sig_s[0] - 1) for x in sig_s) < 1e-12        # contact amplitude: sigma ~ 1/s exactly

    task5_rows = {}
    for label, item in sets.items():
        a_task5 = item["lam4"] / (32 * math.pi * item["M"])
        a_corr = item["lam4"] / (16 * math.pi * item["M"])
        ratio_a = a_corr / a_task5
        ratio_sigma = (8 * math.pi * a_corr ** 2) / (8 * math.pi * a_task5 ** 2)
        assert abs(ratio_a - 2.0) < 1e-12 and abs(ratio_sigma - 4.0) < 1e-12
        task5_rows[label] = {"a_task5_eV_inv": a_task5, "a_pp_correct_eV_inv": a_corr,
                             "a_pm_correct_eV_inv": 2 * a_corr, "a_ratio": ratio_a, "sigma_ratio": ratio_sigma}
    return {
        "amplitudes_tree": amps,
        "o2_decomposition_psi_psibar": dict(zip(("total", "s_channel", "t_channel", "u_channel"), o2_pa)),
        "o2_decomposition_psi_psi": dict(zip(("total", "s_channel", "t_channel", "u_channel"), o2_pp)),
        "detailed_balance_max_rel_error": max_rel,
        "detailed_balance_grid": "400 points per set, s in [4.01, 100] M^2, Sets A-E",
        "scattering_length_sigma_pp_rel_error": err_pp,
        "scattering_length_sigma_pm_rel_error": err_pa,
        "a_pp_formula": "-lam4/(16 pi M)", "a_pm_formula": "-lam4/(8 pi M)",
        "task5_a_scattering_formula": "-lam4/(32 pi M) (experiments/task5/finite_temperature.py line 188, not modified)",
        "task5_mismatch": {"a_ratio_correct_over_task5": 2.0, "sigma_ratio_correct_over_task5": 4.0, "per_set": task5_rows},
    }


# ----------------------------------------------------------------------------------------
# Item 2: mixed relativistic condensate, NR matching
# ----------------------------------------------------------------------------------------

GLQ_X, GLQ_W = leggauss(240)


class Model:
    """Homogeneous complex field, L = |psi_t|^2 - V(|psi|^2); real components psi = (x + i y)/sqrt 2."""

    def __init__(self, mass, lam4, c6):
        self.M, self.lam4, self.c6 = float(mass), float(lam4), float(c6)
        self.xi = self.c6 * self.M ** 2 / self.lam4 ** 2
        self.a = self.lam4 / (8 * self.M ** 2)
        self.b0 = self.c6 / (24 * self.M ** 3)
        self.b_eff = self.b0 * (1 - 0.75 / self.xi)
        self.b_mix = self.b0 * (9 - 45.0 / (8 * self.xi))

    def V(self, rho):
        return self.M ** 2 * rho - 0.5 * self.lam4 * rho ** 2 + self.c6 * rho ** 3 / 3.0

    def dV(self, rho):
        return self.M ** 2 - self.lam4 * rho + self.c6 * rho ** 2

    def pure_E_of_N(self, n):
        """Exact single-component condensate psi = v exp(-i mu t): n = 2 mu rho, E = mu^2 rho + V."""
        f = lambda rho: 2 * rho * math.sqrt(self.dV(rho)) - n
        hi = n / (2 * self.M)
        while f(hi) < 0:
            hi *= 2
        rho = brentq(f, 0.0, hi, xtol=1e-300, rtol=1e-15)
        mu2 = self.dV(rho)
        return mu2 * rho + self.V(rho), math.sqrt(mu2), rho

    def _turning(self, E, Q):
        if Q == 0.0:
            r1, rc = 0.0, 0.0
            f = lambda r: E - self.V(r * r / 2)
        else:
            rc = brentq(lambda r: self.dV(r * r / 2) * r - Q * Q / r ** 3, 1e-9, 1e4, xtol=1e-17, rtol=1e-15)
            f = lambda r: E - self.V(r * r / 2) - Q * Q / (2 * r * r)
            r1 = brentq(f, rc * 1e-3, rc, xtol=1e-18, rtol=1e-15)
        hi = max(rc, 1e-3)
        while f(hi) > 0:
            hi *= 1.5
        r2 = brentq(f, max(rc, 1e-12), hi, xtol=1e-18, rtol=1e-15)
        return r1, r2, f

    def N_of_EQ(self, E, Q):
        """N = n+ + n- = |Q| + (2/pi) int p_r dr  (2 I_r + |Q|, canonical action variables)."""
        Q = abs(Q)
        r1, r2, f = self._turning(E, Q)
        d, rm = (r2 - r1) / 2, (r1 + r2) / 2
        ph = (GLQ_X + 1) * math.pi / 2
        r = rm - d * np.cos(ph)
        integrand = np.sqrt(2 * np.maximum(f(r), 0.0)) * d * np.sin(ph)
        return Q + (2 / math.pi) * float(np.sum(GLQ_W * (math.pi / 2) * integrand))

    def E_of_NQ(self, n, q):
        q = abs(q)
        g = lambda e: self.N_of_EQ(e, q) - n
        lo = self.M * n
        a, b = lo * (1 - 1e-3) - 1e-12, lo * (1 + 1e-3) + 1e-12
        while g(a) > 0:
            a -= lo - a
        while g(b) < 0:
            b += b - lo
        return brentq(g, a, b, xtol=1e-18, rtol=1e-15)

    def E_mixed(self, n_plus, n_minus):
        if n_minus == 0.0:
            return self.pure_E_of_N(n_plus)[0]
        return self.E_of_NQ(n_plus + n_minus, n_plus - n_minus)

    def harmonic_balance(self, n_plus, n_minus, kmax=3, grid=64, tol=1e-15):
        """psi = sum_k c_k exp(-i (w_a + k W) t), W = w_a + w_b; c_0, c_-1 are the primary (+,-) amplitudes.
        Equal mixing gives w_a = w_b and the real odd-harmonic series (+-1, +-3, +-5, ...)."""
        ks = np.arange(-kmax - 1, kmax + 1)
        idx0, idx1 = int(np.where(ks == 0)[0][0]), int(np.where(ks == -1)[0][0])
        nk = len(ks)
        x = np.zeros(nk + 2)
        x[idx0] = math.sqrt(n_plus / (2 * self.M))
        x[idx1] = math.sqrt(n_minus / (2 * self.M))
        x[nk], x[nk + 1] = self.M, 2 * self.M

        def fields(xv):
            c, wa, big = xv[:nk], xv[nk], xv[nk + 1]
            nu = wa + ks * big
            arr = np.zeros(grid, dtype=complex)
            arr[ks % grid] = c
            p = np.fft.fft(arr)
            return c, wa, big, nu, p

        def residual(xv):
            c, wa, big, nu, p = fields(xv)
            rho = np.abs(p) ** 2
            f = np.fft.ifft((self.lam4 * rho - self.c6 * rho ** 2) * p)[ks % grid].real
            res = (self.M ** 2 - nu ** 2) * c - f
            ia = 2 * np.sum((ks + 1) * nu * c ** 2)
            ib = 2 * np.sum(ks * nu * c ** 2)
            return np.concatenate([res, [ia - n_plus, ib - n_minus]])

        scale = max(1.0, math.sqrt(n_plus + n_minus))
        it = 0
        for it in range(80):
            r = residual(x)
            if np.max(np.abs(r)) < tol * scale:
                break
            jac = np.zeros((nk + 2, nk + 2))
            for j in range(nk + 2):
                h = 1e-7 * max(abs(x[j]), 1e-3)
                xp, xm = x.copy(), x.copy()
                xp[j] += h
                xm[j] -= h
                jac[:, j] = (residual(xp) - residual(xm)) / (2 * h)
            x = x - np.linalg.solve(jac, r)
        r = residual(x)
        c, wa, big, nu, p = fields(x)
        rho = np.abs(p) ** 2
        ia = 2 * np.sum((ks + 1) * nu * c ** 2)
        ib = 2 * np.sum(ks * nu * c ** 2)
        energy = float(np.sum(nu ** 2 * c ** 2) + np.mean(self.V(rho)))
        return {"ks": ks, "c": c, "omega_a": float(wa), "omega_b": float(big - wa), "big_omega": float(big),
                "I_a": float(ia), "I_b": float(ib), "excess": energy - self.M * float(ia + ib), "energy": energy,
                "residual": float(np.max(np.abs(r))), "iterations": it}

    def psi_hb(self, sol, t):
        nu = sol["omega_a"] + sol["ks"] * sol["big_omega"]
        phase = np.exp(-1j * nu[:, None] * t[None, :])
        return np.sum(sol["c"][:, None] * phase, axis=0), np.sum((-1j * nu * sol["c"])[:, None] * phase, axis=0)

    def accel(self, x, y, lam4_t=None):
        lam = self.lam4 if lam4_t is None else lam4_t
        rho = 0.5 * (x * x + y * y)
        dv = self.M ** 2 - lam * rho + self.c6 * rho ** 2
        return -dv * x, -dv * y


def richardson_coefficients(model, ratio_x, n0, npts=8, ratio=1.4, source="quad", kmax=3):
    """Fit Delta(n)/n^2 = -a_x + K n + ... at fixed n+/n = x (polynomial extrapolation in n)."""
    ns = n0 * ratio ** (-np.arange(npts))
    vals = []
    for n in ns:
        n_plus, n_minus = ratio_x * n, (1 - ratio_x) * n
        if source == "quad":
            delta = model.E_mixed(n_plus, n_minus) - model.M * n
        else:
            delta = model.harmonic_balance(n_plus, n_minus, kmax=kmax)["excess"]
        vals.append(delta / n ** 2)
    coef = np.polyfit(ns / n0, vals, npts - 1)[::-1] / n0 ** np.arange(npts)
    return float(-coef[0]), float(coef[1])


def analytic_K(model, x):
    return model.b_eff * (1 - 3 * x * (1 - x)) + model.b_mix * x * (1 - x)


def analytic_a_x(model, x):
    return model.a * (x * x + 4 * x * (1 - x) + (1 - x) ** 2)


class Cx:
    """Exact complex rational number (Fractions)."""
    __slots__ = ("r", "i")

    def __init__(self, r=0, i=0):
        self.r, self.i = Fraction(r), Fraction(i)

    def __add__(self, o):
        return Cx(self.r + o.r, self.i + o.i)

    def __mul__(self, o):
        return Cx(self.r * o.r - self.i * o.i, self.r * o.i + self.i * o.r)

    def __bool__(self):
        return self.r != 0 or self.i != 0


def lie_normal_form_coefficients():
    """Exact second-order Lie-series normal form of H = M(|a+|^2+|a-|^2) + H1(rho), H1 = -(lam4/2) rho^2 + (c6/3) rho^3,
    rho = |a+ + conj(a-)|^2 / (2M), units M = lam4 = c6 = 1; monomials a+^i conj(a+)^j a-^k conj(a-)^l.
    Returns first-order quartic, second-order quartic (lam4^2 terms) and first-order sextic coefficients in (I+, I-)."""
    def padd(p, q):
        out = dict(p)
        for m, c in q.items():
            out[m] = out[m] + c if m in out else c
        return {m: c for m, c in out.items() if c}

    def pmul(p, q):
        out = {}
        for m1, c1 in p.items():
            for m2, c2 in q.items():
                m = tuple(u + v for u, v in zip(m1, m2))
                out[m] = out[m] + c1 * c2 if m in out else c1 * c2
        return {m: c for m, c in out.items() if c}

    def pscale(p, s):
        return {m: c * s for m, c in p.items() if c * s}

    def deriv(p, pos):
        out = {}
        for m, c in p.items():
            if m[pos]:
                nm = list(m)
                nm[pos] -= 1
                out[tuple(nm)] = c * Cx(m[pos])
        return out

    def bracket(f, g):
        total = {}
        for pa, pb in ((0, 1), (2, 3)):          # (a, conj a) pairs; {a, conj a} = -i
            total = padd(total, pmul(deriv(f, pa), deriv(g, pb)))
            total = padd(total, pscale(pmul(deriv(f, pb), deriv(g, pa)), Cx(-1)))
        return pscale(total, Cx(0, -1))

    one = Cx(1)
    two_rho = pmul({(1, 0, 0, 0): one, (0, 0, 0, 1): one}, {(0, 1, 0, 0): one, (0, 0, 1, 0): one})
    rho = pscale(two_rho, Cx(Fraction(1, 2)))
    h4 = pscale(pmul(rho, rho), Cx(Fraction(-1, 2)))
    h6 = pscale(pmul(rho, pmul(rho, rho)), Cx(Fraction(1, 3)))

    freq = lambda m: (m[0] - m[1]) + (m[2] - m[3])
    average = lambda p: {m: c for m, c in p.items() if freq(m) == 0}
    nonres = lambda p: {m: c for m, c in p.items() if freq(m) != 0}

    def to_actions(p):
        out = {}
        for m, c in p.items():
            assert m[0] == m[1] and m[2] == m[3] and c.i == 0
            out[(m[0], m[2])] = out.get((m[0], m[2]), 0) + c.r
        return out

    first4, first6 = to_actions(average(h4)), to_actions(average(h6))
    # {H0, W} = -H1nr, {m, H0} = -i w m  =>  W_m = i h_m / w
    gen = {m: c * Cx(0, 1) * Cx(Fraction(1, freq(m))) for m, c in nonres(h4).items()}
    second = to_actions(average(pscale(bracket(nonres(h4), gen), Cx(Fraction(1, 2)))))
    return first4, second, first6


def assert_normal_form():
    first4, second, first6 = lie_normal_form_coefficients()
    assert first4 == {(2, 0): Fraction(-1, 8), (1, 1): Fraction(-1, 2), (0, 2): Fraction(-1, 8)}, first4
    assert first6 == {(3, 0): Fraction(1, 24), (2, 1): Fraction(3, 8), (1, 2): Fraction(3, 8), (0, 3): Fraction(1, 24)}, first6
    assert second == {(3, 0): Fraction(-1, 32), (2, 1): Fraction(-15, 64), (1, 2): Fraction(-15, 64),
                      (0, 3): Fraction(-1, 32)}, second
    return {"first_order_quartic": {str(k): str(v) for k, v in first4.items()},
            "first_order_sextic_per_c6": {str(k): str(v) for k, v in first6.items()},
            "second_order_quartic_per_lam4_sq": {str(k): str(v) for k, v in second.items()},
            "b_eff_second_order_coefficient": "-lam4^2/(32 M^5)",
            "b_mix_second_order_coefficient": "-15 lam4^2/(64 M^5) = -(45/(8 xi)) b0"}


def yoshida4(model, x, y, vx, vy, dt, steps):
    w1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    w0 = -(2.0 ** (1.0 / 3.0)) * w1
    cs = [w1 / 2, (w0 + w1) / 2, (w0 + w1) / 2, w1 / 2]
    ds = [w1, w0, w1, 0.0]
    for _ in range(steps):
        for c, d in zip(cs, ds):
            x += c * dt * vx
            y += c * dt * vy
            if d:
                ax, ay = model.accel(x, y)
                vx += d * dt * ax
                vy += d * dt * ay
    return x, y, vx, vy


def hb_initial_state(model, sol):
    psi0, dpsi0 = model.psi_hb(sol, np.array([0.0]))
    s2 = math.sqrt(2.0)
    return [s2 * psi0[0].real, s2 * psi0[0].imag, s2 * dpsi0[0].real, s2 * dpsi0[0].imag]


def integrator_cross_check(model, n_plus, n_minus, periods=20):
    sol = model.harmonic_balance(n_plus, n_minus, kmax=4)
    period = 2 * math.pi / min(abs(sol["omega_a"]), abs(sol["omega_b"]))
    t_end = periods * period
    s2 = math.sqrt(2.0)
    y0 = hb_initial_state(model, sol)

    def rhs(t, u):
        ax, ay = model.accel(u[0], u[1])
        return [u[2], u[3], ax, ay]

    t_eval = np.linspace(0, t_end, 400)
    rk = solve_ivp(rhs, (0, t_end), y0, method="DOP853", rtol=1e-13, atol=1e-15, t_eval=t_eval)
    psi_hb, _ = model.psi_hb(sol, t_eval)
    amp = np.max(np.abs(psi_hb))
    err_rk = float(np.max(np.abs((rk.y[0] + 1j * rk.y[1]) / s2 - psi_hb)) / amp)
    steps_per_period = 800
    dt = period / steps_per_period
    state = tuple(y0)
    sym_err, t_cur, chunk = 0.0, 0.0, 100
    for _ in range(int(periods * steps_per_period / chunk)):
        state = yoshida4(model, *state, dt, chunk)
        t_cur += chunk * dt
        ref, _ = model.psi_hb(sol, np.array([t_cur]))
        sym_err = max(sym_err, abs((state[0] + 1j * state[1]) / s2 - ref[0]) / amp)

    def energy(u):
        return 0.5 * (u[2] ** 2 + u[3] ** 2) + model.V(0.5 * (u[0] ** 2 + u[1] ** 2))

    e0 = energy(np.array(y0))
    charge = rk.y[0] * rk.y[3] - rk.y[1] * rk.y[2]
    return {"n_plus": n_plus, "n_minus": n_minus, "periods": periods, "dop853_max_rel_dev_from_hb": err_rk,
            "yoshida4_max_rel_dev_from_hb": float(sym_err), "dop853_energy_rel_drift": float(np.max(np.abs(energy(rk.y) / e0 - 1.0))),
            "dop853_charge_abs_drift_over_N": float(np.max(np.abs(charge - charge[0])) / (n_plus + n_minus)),
            "hb_energy_vs_trajectory_rel": float(abs(e0 / sol["energy"] - 1.0)),
            "hb_charge_vs_n_plus_minus_n_minus": float(abs(abs(charge[0]) - (n_plus - n_minus)))}


def adiabatic_invariance(model, n_plus, n_minus, ramp_periods):
    """Slowly ramp lam4 -> 1.5 lam4 (C^2 smooth step) and compare E_end with the prediction E(n+, n-; lam4_end)."""
    sol = model.harmonic_balance(n_plus, n_minus, kmax=4)
    period = 2 * math.pi / min(abs(sol["omega_a"]), abs(sol["omega_b"]))
    t_ramp = ramp_periods * period
    y0 = hb_initial_state(model, sol)
    lam_end = 1.5 * model.lam4

    def lam_t(t):
        u = min(max(t / t_ramp, 0.0), 1.0)
        return model.lam4 + (lam_end - model.lam4) * (u ** 3 * (10 - 15 * u + 6 * u * u))

    def rhs(t, u):
        ax, ay = model.accel(u[0], u[1], lam_t(t))
        return [u[2], u[3], ax, ay]

    out = solve_ivp(rhs, (0, t_ramp), y0, method="DOP853", rtol=1e-12, atol=1e-14)
    u = out.y[:, -1]
    new = Model(model.M, lam_end, model.c6)
    e_end = 0.5 * (u[2] ** 2 + u[3] ** 2) + new.V(0.5 * (u[0] ** 2 + u[1] ** 2))
    q_end = u[0] * u[3] - u[1] * u[2]
    n_start, q_start = n_plus + n_minus, n_plus - n_minus
    e_pred = new.E_of_NQ(n_start, q_start)
    e_start = model.E_mixed(n_plus, n_minus)
    n_end = new.N_of_EQ(e_end, q_end)
    delta_e = e_pred - e_start
    return {"ramp_periods": ramp_periods, "E_start": e_start, "E_end_simulated": float(e_end), "E_end_adiabatic": e_pred,
            "relative_error_vs_energy_change": float(abs(e_end - e_pred) / abs(delta_e)),
            "relative_N_change": float(abs(n_end / n_start - 1.0)),
            "charge_conservation_rel": float(abs(abs(q_end) / q_start - 1.0)),
            "naive_energy_conservation_error_vs_change": float(abs(e_start - e_pred) / abs(delta_e))}


def nr_curves(xi_values):
    xi = np.asarray(xi_values, dtype=float)
    b_eff = 1 - 0.75 / xi
    big_b = 1 - 9.0 / (16 * xi)
    c_mix = 10 - 51.0 / (8 * xi)
    return (2.0 / 3.0) * b_eff / big_b, 9 * big_b / c_mix


def _grid_minimum(func, lo, hi, npts=500):
    """Minimise func(n) over a log grid, then polish; returns None when the minimum is not interior."""
    ns = np.geomspace(lo, hi, npts)
    vals = np.array([func(n) for n in ns])
    j = int(np.argmin(vals))
    if j == 0 or j == npts - 1:
        return None
    res = minimize_scalar(lambda ln: func(math.exp(ln)), bracket=(math.log(ns[j - 1]), math.log(ns[j]), math.log(ns[j + 1])),
                          tol=1e-12)
    return math.exp(res.x)


def exact_phase_points(xi_list, lam4=0.01):
    """Exact relativistic n_cross (E_mix = E_pure at equal total density), n_mix,sat and n_sat versus the NR formulas."""
    rows = []
    for xi in xi_list:
        m = Model(1.0, lam4, xi * lam4 ** 2)
        n_sat_nr = m.a / (2 * m.b_eff)
        n_crit_nr = m.a / (3 * m.b0 * (1 - 9.0 / (16 * xi)))
        n_mixsat_nr = 3 * m.a / (m.b0 * (10 - 51.0 / (8 * xi)))
        row = {"xi": xi, "n_sat_nr": n_sat_nr, "n_crit_nr": n_crit_nr, "n_mixsat_nr": n_mixsat_nr}
        pure = lambda n: m.pure_E_of_N(n)[0]
        mixed = lambda n: m.E_mixed(n / 2, n / 2)
        lo, hi = 1e-3 * n_crit_nr, 20 * n_sat_nr
        n_sat = _grid_minimum(lambda n: pure(n) / n, lo, hi)
        n_mixsat = _grid_minimum(lambda n: mixed(n) / n, lo, hi)
        grid = np.geomspace(lo, hi, 400)
        diff = np.array([mixed(n) - pure(n) for n in grid])
        sign_change = np.where((diff[:-1] < 0) & (diff[1:] >= 0))[0]
        n_cross = None
        if len(sign_change):
            j = int(sign_change[0])
            n_cross = brentq(lambda n: mixed(n) - pure(n), grid[j], grid[j + 1], xtol=1e-14, rtol=1e-12)
        row["n_sat_exact"], row["n_mixsat_exact"], row["n_cross_exact"] = n_sat, n_mixsat, n_cross
        row["ok"] = bool(n_sat and n_mixsat and n_cross)
        rows.append(row)
    return rows


def set_d_collapse():
    """Exact relativistic single-component saturation vs the NR cubic truncation as xi decreases (M = 1, lam4 = 0.1)."""
    rows = []
    for xi in (0.3, 0.4, 0.5, 0.5625, 0.6375, 0.75, 1.0, 1.3125, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0, 1000.0):
        m = Model(1.0, 0.1, xi * 0.01)
        row = {"xi": float(xi), "b_eff_over_b0": 1 - 0.75 / xi, "B_over_b0": 1 - 9.0 / (16 * xi),
               "c_mix_over_b0": 10 - 51.0 / (8 * xi)}
        row["nr_saturation_exists"] = bool(row["b_eff_over_b0"] > 0)
        ns = np.geomspace(1e-3, 1e4, 600)
        e_per = np.array([m.pure_E_of_N(n)[0] / n for n in ns])
        j = int(np.argmin(e_per))
        interior = 0 < j < len(ns) - 1
        row["exact_pure_sat_exists"] = bool(interior)
        if interior:
            res = minimize_scalar(lambda ln: m.pure_E_of_N(math.exp(ln))[0] / math.exp(ln),
                                  bracket=(math.log(ns[j - 1]), math.log(ns[j]), math.log(ns[j + 1])), tol=1e-12)
            row["n_sat_exact"] = math.exp(res.x)
            row["e_bind_over_M_exact"] = 1.0 - float(res.fun)
            if row["nr_saturation_exists"]:
                row["n_sat_nr"] = m.a / (2 * m.b_eff)
                row["n_sat_nr_over_exact"] = row["n_sat_nr"] / row["n_sat_exact"]
        rows.append(row)
    return rows


def item2(sets):
    normal_form = assert_normal_form()
    lam4_ref, mass = 0.1, 1.0
    tables, max_err = {}, {"quad": 0.0, "hb": 0.0}
    for xi, n0 in ((100.0, 0.1), (10.0, 0.3)):
        model = Model(mass, lam4_ref, xi * lam4_ref ** 2 / mass ** 2)
        assert abs(model.xi - xi) < 1e-12
        rows = []
        ns = n0 * 1.4 ** (-np.arange(8))
        vals = [(model.pure_E_of_N(n)[0] - mass * n) / n ** 2 for n in ns]
        coef = np.polyfit(ns / n0, vals, 7)[::-1] / n0 ** np.arange(8)
        err_pure, err_pure_a = abs(coef[1] / model.b_eff - 1.0), abs(-coef[0] / model.a - 1.0)
        rows.append({"ratio": "inf", "x": 1.0, "K_numeric": float(coef[1]), "K_analytic": model.b_eff,
                     "rel_error_K_exact_EOS": float(err_pure), "rel_error_a": float(err_pure_a)})
        assert err_pure < 1e-6 and err_pure_a < 1e-6
        for label, x in (("1", 0.5), ("2", 2.0 / 3.0), ("5", 5.0 / 6.0)):
            a_q, k_q = richardson_coefficients(model, x, n0, source="quad")
            a_h, k_h = richardson_coefficients(model, x, n0, source="hb", kmax=3)
            k_exact = analytic_K(model, x)
            row = {"ratio": label, "x": x, "K_analytic": k_exact, "K_quad": k_q, "K_hb": k_h,
                   "rel_error_K_quad": abs(k_q / k_exact - 1), "rel_error_K_hb": abs(k_h / k_exact - 1),
                   "rel_error_a_quad": abs(a_q / analytic_a_x(model, x) - 1),
                   "rel_error_a_hb": abs(a_h / analytic_a_x(model, x) - 1)}
            if x == 0.5:
                row["b_mix_quad"], row["b_mix_hb"] = 4 * k_q - model.b_eff, 4 * k_h - model.b_eff
                row["b_mix_analytic"] = model.b_mix
                row["rel_error_b_mix_quad"] = abs(row["b_mix_quad"] / model.b_mix - 1)
                row["rel_error_b_mix_hb"] = abs(row["b_mix_hb"] / model.b_mix - 1)
                assert row["rel_error_b_mix_quad"] < 1e-6 and row["rel_error_b_mix_hb"] < 1e-6, row
            rows.append(row)
            max_err["quad"] = max(max_err["quad"], row["rel_error_K_quad"])
            max_err["hb"] = max(max_err["hb"], row["rel_error_K_hb"])
            assert row["rel_error_K_quad"] < 1e-6 and row["rel_error_K_hb"] < 1e-6, row
            assert row["rel_error_a_quad"] < 1e-6 and row["rel_error_a_hb"] < 1e-6, row
        tables[f"xi_{int(xi)}"] = {"lam4": lam4_ref, "c6": model.c6, "n0": n0, "a": model.a, "b0": model.b0,
                                   "b_eff": model.b_eff, "b_mix": model.b_mix, "rows": rows}

    model100 = Model(mass, lam4_ref, 100.0 * lam4_ref ** 2)
    conv = []
    for x in (0.5, 2.0 / 3.0, 5.0 / 6.0):
        n = 0.05
        ref = model100.E_mixed(x * n, (1 - x) * n) - mass * n
        row = {"x": x}
        for kmax in (1, 2, 3, 4):
            sol = model100.harmonic_balance(x * n, (1 - x) * n, kmax=kmax)
            row[f"K{kmax}_rel_excess_error_vs_quad"] = abs(sol["excess"] / ref - 1)
            row[f"K{kmax}_residual"] = sol["residual"]
        conv.append(row)
        assert row["K3_rel_excess_error_vs_quad"] < 1e-8, row
        assert row["K4_rel_excess_error_vs_quad"] <= row["K1_rel_excess_error_vs_quad"], row
    n_plus, n_minus = 0.04, 0.02
    sol = model100.harmonic_balance(n_plus, n_minus, kmax=3)
    assert abs(sol["I_a"] - n_plus) < 1e-13 and abs(sol["I_b"] - n_minus) < 1e-13
    h = 1e-4
    de_plus = (model100.E_mixed(n_plus + h, n_minus) - model100.E_mixed(n_plus - h, n_minus)) / (2 * h)
    de_minus = (model100.E_mixed(n_plus, n_minus + h) - model100.E_mixed(n_plus, n_minus - h)) / (2 * h)
    hamilton_err = max(abs(sol["omega_a"] - de_plus), abs(sol["omega_b"] - de_minus))
    assert hamilton_err < 1e-7, hamilton_err
    integ = integrator_cross_check(model100, 0.04, 0.02)
    integ_eq = integrator_cross_check(model100, 0.03, 0.03)
    for rec in (integ, integ_eq):
        assert rec["dop853_max_rel_dev_from_hb"] < 1e-7 and rec["yoshida4_max_rel_dev_from_hb"] < 1e-4, rec
        assert rec["dop853_energy_rel_drift"] < 1e-10, rec
    ramps = [adiabatic_invariance(model100, 0.04, 0.02, rp) for rp in (20, 40, 80)]
    errs = [r["relative_error_vs_energy_change"] for r in ramps]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-2, errs
    assert all(r["charge_conservation_rel"] < 1e-9 for r in ramps)

    xi_curve = np.geomspace(1.0, 1000.0, 400)
    n_crit_over_sat, n_mixsat_over_crit = nr_curves(xi_curve)
    exact_pts = exact_phase_points([1.0, 1.3125, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0, 300.0, 1000.0])
    assert len([r for r in exact_pts if r["ok"]]) >= 6
    for r in exact_pts:
        if r["ok"] and r["xi"] >= 100:
            assert abs(r["n_cross_exact"] / r["n_crit_nr"] - 1) < 0.05, r
            assert abs(r["n_mixsat_exact"] / r["n_mixsat_nr"] - 1) < 0.05, r
    assert abs(float(nr_curves(21.0 / 16.0)[1]) - 1.0) < 1e-12
    collapse = set_d_collapse()
    sd = sets["D"]
    coeffs = {"xi": sd["xi"], "b_eff_over_b0": 1 - 0.75 / sd["xi"], "B_over_b0": 1 - 9 / (16 * sd["xi"]),
              "c_mix_over_b0": 10 - 51 / (8 * sd["xi"])}
    assert coeffs["b_eff_over_b0"] < 0 and coeffs["B_over_b0"] < 0 and coeffs["c_mix_over_b0"] < 0
    return {"normal_form_exact": normal_form, "richardson": tables, "max_rel_error_K": max_err,
            "hb_convergence": conv, "hb_hamilton_relation_max_abs_error": hamilton_err,
            "integrator_cross_check_asymmetric": integ, "integrator_cross_check_equal": integ_eq,
            "adiabatic_invariance": ramps, "exact_phase_points": exact_pts, "set_d_collapse": collapse,
            "set_d_nr_coefficients": coeffs,
            "sign_change_xi": {"b_eff": 0.75, "B_mixing_penalty": 9.0 / 16.0, "c_mix_saturation": 51.0 / 80.0,
                               "n_mixsat_equals_n_crit": 21.0 / 16.0},
            "_curves": {"xi": xi_curve.tolist(), "n_crit_over_sat": n_crit_over_sat.tolist(),
                        "n_mixsat_over_crit": n_mixsat_over_crit.tolist()}}


# ----------------------------------------------------------------------------------------
# Item 3: 4 -> 2 channels, collective rates, Coleman-Weinberg audit
# ----------------------------------------------------------------------------------------


def minkowski_sq(p):
    return p[0] ** 2 - p[1] ** 2 - p[2] ** 2 - p[3] ** 2


def four_to_two_exchange_sum(reaction):
    """Sum over the 9 two-vertex partitions of M^2/(q^2 - M^2) with all initial quanta at rest (M = 1)."""
    rest = np.array([1.0, 0.0, 0.0, 0.0])
    if reaction == "psi_psi_psibar_psibar_to_psi_psibar":
        kout = np.array([2.0, 0.0, 0.0, math.sqrt(3.0)])
        kbar = np.array([2.0, 0.0, 0.0, -math.sqrt(3.0)])
        legs = [("psi", +1, rest), ("psi", +1, rest), ("psibar", +1, rest), ("psibar", +1, rest),
                ("psi", -1, kbar),        # outgoing antiparticle is created by psi
                ("psibar", -1, kout)]     # outgoing particle is created by psibar
    elif reaction == "psi_psi_psi_psibar_to_psi_psi":
        k1 = np.array([2.0, math.sqrt(3.0), 0.0, 0.0])
        k2 = np.array([2.0, -math.sqrt(3.0), 0.0, 0.0])
        legs = [("psi", +1, rest), ("psi", +1, rest), ("psi", +1, rest), ("psibar", +1, rest),
                ("psibar", -1, k1), ("psibar", -1, k2)]
    else:
        raise ValueError(reaction)
    assert np.allclose(sum(sign * p for _, sign, p in legs), 0.0)
    psi_idx = [i for i, leg in enumerate(legs) if leg[0] == "psi"]
    bar_idx = [i for i, leg in enumerate(legs) if leg[0] == "psibar"]
    assert len(psi_idx) == 3 and len(bar_idx) == 3
    terms = []
    for two in itertools.combinations(psi_idx, 2):
        for one in bar_idx:
            q = sum(legs[i][1] * legs[i][2] for i in list(two) + [one])
            q2 = minkowski_sq(q)
            assert abs(q2 - 1.0) > 1e-9
            terms.append(1.0 / (q2 - 1.0))
    assert len(terms) == 9
    return float(sum(terms)), terms


def phi_loop_series(z, order_shift):
    lm = lambda m: (-1) ** (m + 1) / m
    total = 0.0
    for n in range(3, 70):
        coef = lm(n) + 2 * lm(n - 1) + lm(n - 2)
        total += coef * z ** n if order_shift == 0 else n * coef * z ** (n - 1)
    return total


def phi_loop_g(z):
    z = float(z)
    return phi_loop_series(z, 0) if z < 0.5 else (1 + z) ** 2 * math.log1p(z) - z - 1.5 * z * z


def phi_loop_dg(z):
    z = float(z)
    return phi_loop_series(z, 1) if z < 0.5 else 2 * (1 + z) * math.log1p(z) - 2 * z


def cw_audit(item):
    mass, lam4, c6, kappa = item["M"], item["lam4"], item["c6"], item["kappa"]
    rho0 = 0.75 * lam4 / c6
    z = kappa * rho0 / M_PHI_EV ** 2
    pref = M_PHI_EV ** 4 / (64 * math.pi ** 2)
    v_cw = pref * phi_loop_g(z)
    dv_cw = pref * kappa / M_PHI_EV ** 2 * phi_loop_dg(z)
    e0 = -lam4 * rho0 / 2 + c6 * rho0 ** 2 / 3
    assert abs(e0 / (-3 * lam4 ** 2 / (16 * c6)) - 1) < 1e-12
    u_bind = -rho0 * e0
    h_prime = dv_cw / rho0 - v_cw / rho0 ** 2
    d_rho = -h_prime / (2 * c6 / 3)
    d_u_int = e0 * d_rho + v_cw
    out = {"z": z, "V_CW_at_rho_sat_eV4": v_cw, "u_bind_tree_eV4": u_bind,
           "V_CW_over_u_bind": abs(v_cw) / u_bind, "drho_over_rho": d_rho / rho0,
           "du_bind_over_u_bind": -d_u_int / u_bind,
           "delta_lam4_eff_over_lam4": -kappa ** 2 * math.log1p(z) / (32 * math.pi ** 2) / lam4,
           "kappa2_over_lam4": kappa ** 2 / lam4,
           "delta_M2_quadratic_over_M2": kappa * item["Lambda"] ** 2 / (32 * math.pi ** 2) / mass ** 2,
           "m_phi_eff_eV": math.sqrt(M_PHI_EV ** 2 + kappa * rho0)}
    if abs(d_rho / rho0) > 1e-9:
        zf = lambda r: kappa * r / M_PHI_EV ** 2
        f_prime = lambda r: (-lam4 / 2 + 2 * c6 * r / 3 + pref * kappa / M_PHI_EV ** 2 * phi_loop_dg(zf(r)) / r
                             - pref * phi_loop_g(zf(r)) / r ** 2)
        span = 10 * abs(d_rho / rho0) + 1e-3
        root = brentq(f_prime, rho0 * (1 - span), rho0 * (1 + span), xtol=1e-300, rtol=1e-14)
        out["drho_over_rho_direct"] = root / rho0 - 1.0
        out["direct_vs_first_order_rel"] = abs((root / rho0 - 1.0) / (d_rho / rho0) - 1.0)
    return out


def collective_rates(item, exch_sums):
    mass, lam4, c6, kappa, xi = item["M"], item["lam4"], item["c6"], item["kappa"], item["xi"]
    rho0 = item["rho_sat"]
    n = 2 * mass * rho0
    n_plus = n_minus = n / 2
    phase_space = math.sqrt(3.0) / (16 * math.pi)      # p_f/(4 pi sqrt s), sqrt s = 4M, p_f = sqrt 3 M
    flux = (2 * mass) ** 4
    rates = {}
    for reaction, sym_final in (("psi_psi_psibar_psibar_to_psi_psibar", 1.0), ("psi_psi_psi_psibar_to_psi_psi", 0.5)):
        s_sum = exch_sums[reaction][0]
        contact = -12.0 * c6
        exchange = -4.0 * lam4 ** 2 * s_sum / mass ** 2
        total = contact + exchange
        mult = (n_plus ** 2 / 2) * (n_minus ** 2 / 2) if reaction.startswith("psi_psi_psibar") else (n_plus ** 3 / 6) * n_minus
        per_particle = 2.0 * mult * total ** 2 * sym_final * phase_space / flux / n     # each event removes 2 quanta
        rates[reaction] = {"amp_contact_eV_m2": contact, "amp_exchange_eV_m2": exchange, "amp_total_eV_m2": total,
                           "exchange_over_contact": exchange / contact, "exchange_over_contact_times_xi": exchange / contact * xi,
                           "Gamma_per_particle_eV": per_particle, "Gamma_per_particle_s": per_particle / HBAR_EV_S}
    gamma_42 = sum(r["Gamma_per_particle_eV"] for r in rates.values())
    m_eff2 = M_PHI_EV ** 2 + kappa * rho0
    beta_phi = math.sqrt(max(1 - m_eff2 / mass ** 2, 0.0))
    sigma_v = kappa ** 2 * beta_phi / (64 * math.pi * mass ** 2)      # psi psibar -> phi phi at threshold
    gamma_ann = n_minus * sigma_v
    gamma_res = kappa * rho0 / (4 * mass) if m_eff2 < mass ** 2 else 0.0
    model = Model(mass, lam4, c6)
    lam_spin = n * (model.a - 3 * n * model.b0 * (1 - 9.0 / (16 * xi)))
    gamma_spin = max(-lam_spin, 0.0)
    return {"n_total_eV3": n, "nr_valid_xi_ge_10": bool(xi >= 10.0), "channels_4to2": rates,
            "Gamma_4to2_eV": gamma_42, "Gamma_4to2_s": gamma_42 / HBAR_EV_S,
            "Gamma_ann_incoherent_eV": gamma_ann, "Gamma_ann_incoherent_s": gamma_ann / HBAR_EV_S,
            "Gamma_ann_coherent_resonance_scale_eV": gamma_res, "Gamma_ann_coherent_resonance_scale_s": gamma_res / HBAR_EV_S,
            "Gamma_spin_eV": gamma_spin, "Gamma_spin_s": gamma_spin / HBAR_EV_S,
            "ratio_4to2_over_ann_incoherent": gamma_42 / gamma_ann if gamma_ann > 0 else None,
            "ratio_4to2_over_spin": gamma_42 / gamma_spin if gamma_spin > 0 else None,
            "note": "order-of-magnitude threshold estimate: incoherent, initial quanta at rest, no Bose enhancement"}


def item3(sets):
    names = ("psi_psi_psibar_psibar_to_psi_psibar", "psi_psi_psi_psibar_to_psi_psi")
    exch = {r: four_to_two_exchange_sum(r) for r in names}
    assert math.factorial(3) * math.factorial(3) == 36
    per_set = {}
    for label, item in sets.items():
        cw = cw_audit(item)
        rates = collective_rates(item, exch)
        per_set[label] = {"name": item["name"], "status": item["status"], "M_eV": item["M"], "lam4": item["lam4"],
                          "lam6": item["lam6"], "Lambda_eV": item["Lambda"], "kappa": item["kappa"], "c6_eV_m2": item["c6"],
                          "xi": item["xi"], "rho_sat_eV2": item["rho_sat"], "cw": cw, "rates": rates}
        assert cw["V_CW_over_u_bind"] < 1.0
        if "direct_vs_first_order_rel" in cw:
            assert cw["direct_vs_first_order_rel"] < 1e-3, cw
    assert per_set["C"]["cw"]["z"] > 1 and per_set["E"]["cw"]["z"] > 1
    assert abs(per_set["E"]["cw"]["z"] / 7.5e8 - 1.0) < 1e-12
    return {"exchange_partitions": {k: {"exchange_sum_dimless": v[0], "terms": v[1]} for k, v in exch.items()},
            "per_set": per_set}


# ----------------------------------------------------------------------------------------
# Figures, serialisation
# ----------------------------------------------------------------------------------------


def make_figures(res):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        r2, r3 = res["item2"], res["item3"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        curves = r2["_curves"]
        xi = np.array(curves["xi"])
        ax = axes[0]
        ax.semilogx(xi, curves["n_crit_over_sat"], label=r"$n_{crit}/n_{sat,NR}$ (NR analytic)")
        ax.semilogx(xi, curves["n_mixsat_over_crit"], label=r"$n_{mix,sat}/n_{crit}$ (NR analytic)")
        pts = [p for p in r2["exact_phase_points"] if p["ok"]]
        ax.semilogx([p["xi"] for p in pts], [p["n_cross_exact"] / p["n_sat_nr"] for p in pts], "o", ms=5,
                    label=r"$n_{cross}/n_{sat,NR}$ (exact relativistic)")
        ax.semilogx([p["xi"] for p in pts], [p["n_mixsat_exact"] / p["n_cross_exact"] for p in pts], "s", ms=5,
                    label=r"$n_{mix,sat}/n_{cross}$ (exact relativistic)")
        ax.axvline(21 / 16, color="gray", ls=":", lw=1)
        ax.set_xlabel(r"$\xi = c_6 M^2/\lambda_4^2$")
        ax.set_ylabel("density ratio")
        ax.set_title(r"Mixed-phase density ratios vs $\xi$ (dotted: $\xi=21/16$)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="center right")
        ax = axes[1]
        xs = np.linspace(0.3, 3.0, 400)
        ax.plot(xs, 1 - 0.75 / xs, label=r"$b_{eff}/b_0$")
        ax.plot(xs, 1 - 9 / (16 * xs), label=r"$B/b_0$ (mixing penalty)")
        ax.plot(xs, (10 - 51 / (8 * xs)) / 10, label=r"$c_{mix}/(10\,b_0)$ (equal-mix saturation)")
        ax.axhline(0, color="k", lw=0.6)
        ax.axvline(0.5, color="red", ls="--", label=r"Set D ($\xi=0.5$)")
        for xv in (9 / 16, 51 / 80, 0.75):
            ax.axvline(xv, color="gray", ls=":", lw=0.8)
        ax.set_ylim(-3, 1.2)
        ax.set_xlabel(r"$\xi$")
        ax.set_ylabel("NR coefficient / b0")
        ax.set_title("NR expansion breakdown (zeros at 9/16, 51/80, 3/4)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / FIGURE_NAMES[0], dpi=140)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
        ax = axes[0]
        for key, marker in (("xi_100", "o"), ("xi_10", "s")):
            rows = [r for r in r2["richardson"][key]["rows"] if r["ratio"] != "inf"]
            ax.semilogy(range(len(rows)), [max(r["rel_error_K_quad"], 1e-16) for r in rows], marker + "-", label=f"quadrature, {key}")
            ax.semilogy(range(len(rows)), [max(r["rel_error_K_hb"], 1e-16) for r in rows], marker + "--", label=f"harmonic balance, {key}")
        ax.axhline(1e-6, color="red", ls=":", label="tolerance 1e-6")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["n+/n- = 1", "n+/n- = 2", "n+/n- = 5"])
        ax.set_ylabel("relative error of cubic coefficient K")
        ax.set_title("Richardson-extracted O(n^3) coefficient")
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
        ax = axes[1]
        for row in r2["hb_convergence"]:
            ax.semilogy([1, 2, 3, 4], [max(row[f"K{k}_rel_excess_error_vs_quad"], 1e-17) for k in (1, 2, 3, 4)], "o-",
                        label=f"n+/n = {row['x']:.3f}")
        ax.set_xlabel("truncation K (harmonics up to 2K+1)")
        ax.set_ylabel("rel. error of u - M N vs quadrature")
        ax.set_title("Harmonic balance convergence (xi=100, n=0.05)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        ax = axes[2]
        ramps = r2["adiabatic_invariance"]
        ax.loglog([r["ramp_periods"] for r in ramps], [r["relative_error_vs_energy_change"] for r in ramps], "o-",
                  label="adiabatic invariants (n+, n-)")
        ax.loglog([r["ramp_periods"] for r in ramps], [r["naive_energy_conservation_error_vs_change"] for r in ramps],
                  "s--", label="naive energy conservation")
        ax.set_xlabel("ramp duration (periods)")
        ax.set_ylabel("|E_end - E_pred| / |E change|")
        ax.set_title("Adiabatic invariance of (n+, n-)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / FIGURE_NAMES[1], dpi=140)
        plt.close(fig)

        per = r3["per_set"]
        labels = list(per)
        xpos = np.arange(len(labels))
        tick = [f"Set {k}" for k in labels]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
        ax = axes[0]
        vals = [max(per[k]["cw"]["V_CW_over_u_bind"], 1e-60) for k in labels]
        ax.semilogy(xpos, vals, "o-")
        for i, k in enumerate(labels):
            ax.annotate(f"z={per[k]['cw']['z']:.2g}", (xpos[i], vals[i]), fontsize=7, textcoords="offset points", xytext=(4, 6))
        ax.set_xticks(xpos)
        ax.set_xticklabels(tick)
        ax.set_ylabel("|V_CW(rho_sat)| / u_bind")
        ax.set_title("One-loop phi-loop CW vs tree binding")
        ax.grid(alpha=0.3)
        ax = axes[1]
        ax.semilogy(xpos - 0.05, [max(abs(per[k]["cw"]["drho_over_rho"]), 1e-60) for k in labels], "o-", label="|d rho_sat / rho_sat|")
        ax.semilogy(xpos + 0.05, [max(abs(per[k]["cw"]["du_bind_over_u_bind"]), 1e-60) for k in labels], "s-", label="|d u_bind / u_bind|")
        ax.set_xticks(xpos)
        ax.set_xticklabels(tick)
        ax.set_ylabel("relative shift of saturation point")
        ax.set_title("CW shift of the saturation point")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        ax = axes[2]
        series = (("Gamma_4to2_s", "4 to 2 (tree estimate)"), ("Gamma_ann_incoherent_s", "annihilation psi psibar to phi phi"),
                  ("Gamma_spin_s", "spinodal growth (NR; 0 if stable)"))
        floor = 1e-40
        for j, (key, lab) in enumerate(series):
            ax.bar(xpos + (j - 1) * 0.25, np.log10([max(per[k]["rates"][key], floor) for k in labels]), 0.25, label=lab)
        ax.set_xticks(xpos)
        ax.set_xticklabels(tick)
        ax.set_ylabel("log10 rate per particle [1/s] (floor -40)")
        ax.set_title("Collective rates at n = n_sat")
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / FIGURE_NAMES[2], dpi=140)
        plt.close(fig)
        caught = [str(w.message) for w in wlist]
    glyph = [m for m in caught if "glyph" in m.lower() or "missing from font" in m.lower()]
    assert not glyph, glyph
    return {"files": list(FIGURE_NAMES), "glyph_warning_count": len(glyph), "other_matplotlib_warnings": len(caught) - len(glyph)}


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        if not math.isfinite(value):
            raise ValueError("non-finite value in summary")
        return value
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    return obj


def main():
    sets = load_sets()
    res = {"task": "task7a_mixed_eft_matching", "sets": sets, "set_E_status": sets["E"]["status"],
           "conventions": {"units": "hbar=c=1, eV", "metric": "(+,-,-,-)", "m_phi_eV": M_PHI_EV, "xi": "c6 M^2/lam4^2",
                           "density_definition": "n+ = I_a, n- = I_b: canonical actions (adiabatic invariants) of the two circular "
                                                 "modes; n+ - n- = Noether charge density Q, n+ + n- = 2 I_r + |Q|"}}
    res["item1"] = audit_two_to_two(sets)
    res["item2"] = item2(sets)
    res["item3"] = item3(sets)
    res["figures"] = make_figures(res)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    summary = to_jsonable(res)
    text = json.dumps(summary, indent=2, ensure_ascii=True)
    assert "C:/" not in text and "C:\\\\" not in text
    (RESULT_DIR / "summary.json").write_text(text + "\n", encoding="utf-8")
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    env = (f"python=={platform.python_version()}\nnumpy=={np.__version__}\nscipy=={scipy.__version__}\n"
           f"matplotlib=={matplotlib.__version__}\nscript_sha256(task7a_mixed_eft_matching.py)={script_hash}\n")
    (RESULT_DIR / "environment.txt").write_text(env, encoding="utf-8")
    with (RESULT_DIR / "set_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["set", "status", "xi", "z", "V_CW_over_u_bind", "drho_over_rho", "du_bind_over_u_bind",
                         "Gamma_4to2_per_s", "Gamma_ann_incoherent_per_s", "Gamma_spin_per_s"])
        for k, v in summary["item3"]["per_set"].items():
            writer.writerow([k, v["status"], v["xi"], v["cw"]["z"], v["cw"]["V_CW_over_u_bind"], v["cw"]["drho_over_rho"],
                             v["cw"]["du_bind_over_u_bind"], v["rates"]["Gamma_4to2_s"], v["rates"]["Gamma_ann_incoherent_s"],
                             v["rates"]["Gamma_spin_s"]])
    print("task7a: all assertions passed")
    print("max rel error of cubic coefficient K (quad, hb):", summary["item2"]["max_rel_error_K"])
    print("detailed balance max rel error:", summary["item1"]["detailed_balance_max_rel_error"])
    for k, v in summary["item3"]["per_set"].items():
        print(f"Set {k} [{v['status']}] xi={v['xi']:.4g} z={v['cw']['z']:.4g} |Vcw|/ub={v['cw']['V_CW_over_u_bind']:.3e} "
              f"drho/rho={v['cw']['drho_over_rho']:.3e} G42={v['rates']['Gamma_4to2_s']:.3e}/s "
              f"Gann={v['rates']['Gamma_ann_incoherent_s']:.3e}/s Gspin={v['rates']['Gamma_spin_s']:.3e}/s")


if __name__ == "__main__":
    main()
