"""Equal-mass free-space compact oscillator trials with exact exchange.

These Rayleigh--Ritz upper bounds are not Hartree--Fock minima or fixed-node
energies. Oscillator functions are trial orbitals; no physical trap is added.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import product, combinations
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss

from .stage2_svm import couplings

CASES = [('I_rank1_matched', 0.), *[(f'II_rank2_eta_{e:g}'.replace('.', 'p'), e)
                                   for e in (.25, .5, 1., 2.)]]


@lru_cache(None)
def integrals(order=4):
    """Unit-width direct/exchange integrals on Cartesian s,p orbitals.

    In 1/r's Gaussian integral, y=(r1+r2)/sqrt(2) stays normal and
    x=(r1-r2)/sqrt(2) is narrowed by sqrt(1-u²), with u in [0,1].
    After the Jacobian, only even polynomials survive the normal averages.
    All Gaussian moments and the final polynomial in u are exact at order 4.
    """
    herm, w = hermgauss(order)
    t = np.array(list(product(herm, repeat=3)))
    v = np.prod(np.array(list(product(w, repeat=3))), axis=1)/np.pi**1.5
    points, weights = leggauss(order)
    J, K = np.zeros((4,4)), np.zeros((4,4))
    for u, weight in zip((points+1)/2, weights/2):
        x = t[:,None,:]*np.sqrt(1-u*u)
        y = t[None,:,:]
        a = np.concatenate((np.ones(x.shape[:1]+y.shape[1:2]+(1,)), y+x), axis=-1)
        b = a.copy()
        b[...,1:] = y-x
        scale = weight*np.sqrt(2/np.pi)
        J += scale*np.einsum('i,j,ija,ijb->ab',v,v,a*a,b*b)
        ab = a*b
        K += scale*np.einsum('i,j,ija,ijb->ab',v,v,ab,ab)
    return J, K


def configurations(n, pol):
    """Exhaust Cartesian p occupations in each spin sector, no s holes."""
    if not 1 <= n <= 4 or not n//2 <= pol <= n:
        raise ValueError('Requires 1..4 particles/species and n//2 <= up <= n')
    def spin_orbitals(count, spin):
        if count == 0:
            return [()]
        return [((0, spin),)+tuple((j, spin) for j in js)
                for js in combinations(range(1,4),count-1)]
    return [a+b for a,b in product(spin_orbitals(pol,0), spin_orbitals(n-pol,1))]


def coefficient(occupations, g, fermionic=(True,True,True), order=4):
    obs = [(s, j, spin) for s, occ in enumerate(occupations) for j,spin in occ]
    N = len(obs)
    J, K = integrals(order)
    direct = exchange = 0.
    for (a,j,s),(b,k,r) in combinations(obs,2):
        direct += g[a,b]*J[j,k]
        if a == b and fermionic[a] and s == r:
            exchange -= g[a,a]*K[j,k]
    shells = sum(j!=0 for _,j,_ in obs)
    # Every spin block has an s orbital (or is empty), so common translation
    # is an elementary column operation on every polynomial determinant.
    # The remaining COM Gaussian carries exactly 3/4 unit kinetic.
    return .75*(N-1)+.5*shells, direct, exchange


def row(case, eta, n, tag, occupations, g, fermionic):
    N = 3*n
    t,j,k = coefficient(occupations,g,fermionic)
    v = j+k
    inv_width = max(-v/(2*t),0.)
    T = t*inv_width**2
    return dict(candidate=case, eta=eta, n_particles=N, sector=tag,
                occupied_s0_px1_py2_pz3=occupations, species_fermionic=fermionic,
                T_at_unit_width=t, V_direct_at_unit_width=j,
                V_exchange_at_unit_width=k, width_inverse=inv_width,
                intrinsic_rms=(np.sqrt(2*t/N)/inv_width if inv_width else None),
                upper_energy=T+v*inv_width, internal_T=T, per_particle=(T+v*inv_width)/N,
                p_rms=np.sqrt(2*T/N),
                virial_abs_residual=abs(2*T+v*inv_width))


def run(output):
    j4,k4=integrals(4)
    j8,k8=integrals(8)
    err=float(max(np.max(abs(j4-j8)),np.max(abs(k4-k8))))
    assert err<1e-12
    rows=[]
    orientation_audit=[]
    sectors=('boson_or_distinguishable','spin_1_2_min_polarization',
             'spin_1_2_fully_polarized','A_bosonic_BC_spin_1_2_min_polarization')
    for case,eta in CASES:
        g=couplings(case,eta)
        for n in range(1,5):
            base=((0,0),)*n
            least=configurations(n,(n+1)//2)
            most=configurations(n,n)
            candidate_sets=((([base],)*3, (False,)*3), ((least,)*3, (True,)*3),
                            ((most,)*3, (True,)*3), (([base],least,least),(False,True,True)))
            for tag,(sets,flags) in zip(sectors,candidate_sets):
                out=[row(case,eta,n,tag,occ,g,flags) for occ in product(*sets)]
                rows.append(min(out,key=lambda x:x['upper_energy']))
                orientation_audit.append(dict(candidate=case, n_particles=3*n,
                    sector=tag, columns=['occupations','upper_energy'],
                    energy_upper_by_cartesian_configuration=[[r['occupied_s0_px1_py2_pz3'], r['upper_energy']] for r in out]))
    assert max(x['virial_abs_residual'] for x in rows)<1e-12
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(
        method='Untrapped intrinsic Rayleigh--Ritz compact common-width trial; all Cartesian s,p shell arrangements tested for fixed per-species spin projections; exact Coulomb and exchange moments by polynomial quadrature.',
        limitations='Each row is an upper bound in the specified sector, not a many-body solver estimate. Differences of upper bounds do not prove ordering or bound a physical gap. Intrinsic radii are for these trial functions. No continuum, spin projection on total S, interspecies exchange, or correlated fermion optimization.',
        p_rms_note='Equal masses. For physical peak Coulomb coupling alpha_max in hbar=c=1, v_rms/c = (alpha_max/3) times p_rms; alpha_max not fixed.',
        assumptions=dict(masses=[1.,1.,1.], normalization='max attractive pair magnitude = 3',
                         comparisons='The equality of the boson and unlabelled-statistics ground infimum follows by positivity; these trials only reproduce it in their own ansatz. n<=2 minimally polarized spatial trial equals boson by using opposite spins.'),
        quadrature=dict(order_4_8_max_abs_delta=err, direct_integrals=j4.tolist(),exchange_integrals=k4.tolist()),
        rows=rows,configurations=orientation_audit),separators=(',',':'),allow_nan=False)+'\n')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/gauge_comparison/many_body/statistics_comparison.json'))
    run(parser.parse_args().output)
