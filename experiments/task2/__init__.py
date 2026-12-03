"""Task 2: Electromagnetic--Magic Field Interaction in Real Dispersive Media.

Self-contained package implementing first-principles coupled Maxwell-phi
propagation, 4-component scattering/transfer-matrix solver, energy-momentum
balance, six-medium comparison, oblique interfaces, stratified/inhomogeneous
media, and independent mana-background (Delta m_phi^2) effects.
"""

from __future__ import annotations

import numpy as np

# Verified baseline physical constants matching experiments/matter_stability.py
# and experiments/conversion_scales.py exactly.
ALPHA: float = 7.2973525643e-3
CHARGE_HL: float = float(np.sqrt(4.0 * np.pi * ALPHA))
ELECTRON_MASS_EV: float = 510998.95069
HBARC_EV_FM: float = 197326980.4
HBARC_EV_M: float = HBARC_EV_FM * 1e-15
LIGHT_SPEED: float = 299792458.0
EV_JOULE: float = 1.602176634e-19
HBAR_JS: float = HBARC_EV_M * EV_JOULE / LIGHT_SPEED
MU_ZERO: float = 1.25663706127e-6
EPS_ZERO: float = 1.0 / (MU_ZERO * LIGHT_SPEED**2)
BOHR_MAGNETON_EV_T: float = 5.7883817982e-5
TESLA_EV_SQUARED: float = 2.0 * ELECTRON_MASS_EV * BOHR_MAGNETON_EV_T / CHARGE_HL
DENSITY_EV4_TO_SI: float = EV_JOULE / (HBARC_EV_M**3)
FLUX_EV4_TO_SI: float = LIGHT_SPEED * DENSITY_EV4_TO_SI

# Representative magic-field baseline from ORIGINAL_REQUEST.md / SPEC.md
DEFAULT_M_PHI_EV: float = 1e-5
DEFAULT_G_ME: float = 1e-5
DEFAULT_G_EV_INV: float = DEFAULT_G_ME / ELECTRON_MASS_EV
DEFAULT_OMEGA_EV: float = 2.0


def verify_unit_identities() -> dict[str, float]:
    """Verify exact SI <-> Heaviside-Lorentz conversion identities."""
    lhs = DENSITY_EV4_TO_SI * (TESLA_EV_SQUARED**2)
    rhs = 1.0 / MU_ZERO
    rel_err = abs(lhs - rhs) / rhs
    if rel_err >= 1e-8:
        raise AssertionError(f"Unit identity mismatch: rel_err={rel_err}")
    return {
        "tesla_ev2": TESLA_EV_SQUARED,
        "density_ev4_to_si": DENSITY_EV4_TO_SI,
        "flux_ev4_to_si": FLUX_EV4_TO_SI,
        "rel_err": float(rel_err),
    }


__all__ = [
    "ALPHA",
    "CHARGE_HL",
    "ELECTRON_MASS_EV",
    "HBARC_EV_FM",
    "HBARC_EV_M",
    "LIGHT_SPEED",
    "EV_JOULE",
    "HBAR_JS",
    "MU_ZERO",
    "EPS_ZERO",
    "BOHR_MAGNETON_EV_T",
    "TESLA_EV_SQUARED",
    "DENSITY_EV4_TO_SI",
    "FLUX_EV4_TO_SI",
    "DEFAULT_M_PHI_EV",
    "DEFAULT_G_ME",
    "DEFAULT_G_EV_INV",
    "DEFAULT_OMEGA_EV",
    "verify_unit_identities",
]
