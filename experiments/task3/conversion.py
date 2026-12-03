"""Flux-normalized converters and an optimistic reciprocal one-port cycle."""

import math

import numpy as np

from experiments.task1.model_a_physics import G_PHI_EV_INV, TESLA_EV_SQUARED

from .cavity import HBARC_EV_M, MASS_PHI_EV


def magnetic_slab(omega, field_t, length_m, plasma_mass=0.):
    """Exact normal incidence in identical lossless leads, B only in the slab."""
    coupling = omega * G_PHI_EV_INV * TESLA_EV_SQUARED * field_t
    # Factorized squares retain precision near the scalar threshold.
    lead_sq = np.array([(omega-plasma_mass)*(omega+plasma_mass),
                        (omega-MASS_PHI_EV)*(omega+MASS_PHI_EV)])
    lead_k = np.sqrt(lead_sq)
    values, vectors = np.linalg.eigh(np.diag(lead_sq)+np.array([[0., coupling], [coupling, 0.]]))
    wave = np.sqrt(values.astype(complex))
    length = length_m/HBARC_EV_M
    phase = np.exp(1j*wave*length)
    lead = np.diag(1/np.sqrt(lead_k))
    lead_derivative = 1j*np.diag(np.sqrt(lead_k))
    slab = vectors
    slab_derivative = 1j*vectors*wave
    zero = np.zeros((2, 2))
    # Pin each evanescent exponential to the interface from which it decays.
    matching = np.block([[lead, -slab, -slab*phase, zero],
                         [-lead_derivative, -slab_derivative, slab_derivative*phase, zero],
                         [zero, slab*phase, slab, -lead],
                         [zero, slab_derivative*phase, -slab_derivative, -lead_derivative]])
    solved = np.linalg.solve(matching, np.vstack((-lead, -lead_derivative, zero, zero)))
    reflected, transmitted = solved[:2], solved[-2:]
    unitarity = reflected.conj().T@reflected+transmitted.conj().T@transmitted-np.eye(2)
    return (float(abs(transmitted[1, 0])**2), float(abs(transmitted[0, 1])**2),
            float(np.max(abs(unitarity))))


def reciprocal_cycle(capacity_j, mana_kg, tau_s, forward, reverse,
                     charge_s=1., hold_s=86400., discharge_s=1., incident_w=1.):
    load = -math.expm1(-charge_s/tau_s)
    unload = -math.expm1(-discharge_s/tau_s)
    surviving = math.exp(-hold_s/tau_s)
    input_j = min(incident_w*charge_s, capacity_j/(forward*load)) if forward*load > 0 else 0.
    charged = input_j*forward*load
    recovered = charged*surviving*unload*reverse
    return {
        'roundtrip_efficiency': forward*load*surviving*unload*reverse,
        'stored_j': charged, 'recovered_j': recovered,
        'charge_wall_w': input_j/charge_s, 'charge_into_mode_w': charged/charge_s,
        'discharge_em_w': recovered/discharge_s,
        'charge_mode_w_per_mana_kg': charged/(charge_s*mana_kg),
        'discharge_em_w_per_mana_kg': recovered/(discharge_s*mana_kg),
    }
