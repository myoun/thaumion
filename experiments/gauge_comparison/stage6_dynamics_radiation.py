"""Selected recoil-corrected Stage VI radiative rates (never full lifetimes)."""
from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path
import numpy as np

from .stage5_capture import recoil
from .stage5_mixed import calibrated_portal
from .stage5_sources import data_stages, cross_density_slope, finite_q_ground_odd
from . import stage4_control
from .stage6_dynamics import emit, physical_anchor, CONTROL, FIG


def scalar_mapping(eps,physical_alpha_slopes,dark_dlnZ):
    """Derivative coefficients relative to the effective switched-on dark Coulomb terms.

    Bare kinetic mixing coefficient is fixed. Choose bare ordinary diagonal
    derivative to reproduce observed d ln(alpha)=d ln(J_o^T K^-1 J_o).
    """
    W=1/(1-eps**2)
    z=np.array(dark_dlnZ,dtype=float)
    a=np.array(physical_alpha_slopes,dtype=float)
    d_em=-a/W-eps**2*z[0]
    return np.vstack((W*(z[0]+eps**2*d_em),z[1])),d_em


def channel_rows(ba,Q,eps,p,radial_angular):
    ms=p['scalar_mass_eV']; E0=p['Eunit_m0_alpha2_eV']; me=p['me_eV']; al=p['alpha_EM']
    b=data_stages(ba,(1.,1.,1.),Q)
    source_map,dEm=scalar_mapping(eps,p['dln_alpha_times_TeV'],p['dln_Z_mana_times_TeV'])
    slope=cross_density_slope(b,Q,(1.,1.,1.))
    branches=[]; ground_R=3*me+E0*b['energies'][0]
    for i in (1,2):
        gap=E0*(b['energies'][i]-b['energies'][0])
        recoil_ph=recoil(gap,ground_R,0.)
        kk=recoil_ph['momentum']
        Ei=ground_R+gap
        # Electric dipole length operator in Bohr length units 1/(m0 alpha).
        dip=b['dip'][:,0,i].copy()
        if abs(dip[1-(i-1)])<1e-5:
            # Associated branch has exact B/C exchange parity at equal masses.
            dip[1-(i-1)]=0.
        d_eV_inv=dip/(me*al)
        # At leading order: exact two-body q and phase-space Jacobian; not all
        # relativistic corrections to the E1 current (order recoil q/M).
        ef_over_ei=(ground_R+recoil_ph['final_kinetic'])/Ei
        fac=(4./3.)*al*kk**3*ef_over_ei
        ordinary_gamma=fac*(eps*d_eV_inv[0])**2
        orthogonal_gamma=fac*((1-eps**2)*d_eV_inv[0]**2+d_eV_inv[1]**2)
        gauge=ordinary_gamma+orthogonal_gamma
        scalar=[]
        for j,m in enumerate(ms):
            rr=recoil(gap,ground_R,m)
            if not rr['open']:
                scalar.append(dict(scalar_index=j,mass_eV=m,recoil=rr,channel_open=False,
                                   rate_eV=0.,rate_s_inverse=0.))
                continue
            q=rr['momentum']; qdim=q/(me*al)
            _,form=finite_q_ground_odd(b,Q,(1.,1.,1.),qdim,
                                       radial_nodes=radial_angular[0],angular_nodes=radial_angular[1])
            # For equal masses, swapping B,C leaves each diagonal-field/gauge
            # energy source invariant, while e1 is odd; no scalar amplitude.
            F_num=float(source_map[:,j]@form[:,i-1])*E0*1e-12
            F_small=float(source_map[:,j]@slope[:,i-1])*qdim*E0*1e-12
            G=F_num if i==1 else 0.
            avg_abs_sq=G*G/3
            gamma=q/(2*np.pi)*(ground_R+rr['final_kinetic'])/Ei*avg_abs_sq
            scalar.append(dict(scalar_index=j,mass_eV=m,recoil=rr,channel_open=True,
                               k_over_m_e_alpha_EM=qdim,uniform_amplitude_parity_zero=True,
                               exact_BC_selection_zero=(i==2),F_z_dimensionless_pair_only=G,
                               F_z_raw_basis_residual=F_num,F_z_leading_q_dimensionless=F_small,
                               angular_average_abs_source_squared=avg_abs_sq,rate_eV=gamma,
                               rate_s_inverse=gamma/p['hbar_eV_s']))
        lower_same_parity = float(b['energies'][i]-b['energies'][1])*E0 if i==2 else None
        branches.append(dict(state=b['labels'][i],state_energy_eV=float(b['energies'][i])*E0,
                             gap_to_ground_eV=gap,ground_mass_eV=ground_R,
                             breakup_threshold_minus_initial_eV=(b['threshold']-b['energies'][i])*E0,
                             massless_recoil=recoil_ph,gauge_E1_dipole_in_a0=dip.tolist(),
                             exact_ordinary_electric_E1_BC_forbidden=(i==2),
                             massless_E1_to_ground=dict(
                                 inclusive_gamma_eV=gauge,inclusive_gamma_s_inverse=gauge/p['hbar_eV_s'],
                                 ordinary_current_gamma_eV=ordinary_gamma,
                                 ordinary_current_gamma_s_inverse=ordinary_gamma/p['hbar_eV_s'],
                                 orthogonal_vector_gamma_s_inverse=orthogonal_gamma/p['hbar_eV_s'],
                                 ordinary_aligned_fraction=ordinary_gamma/gauge if gauge>0 else None,
                                 direct_ground_channel_inverse_rate_s=p['hbar_eV_s']/gauge if gauge>0 else None),
                             scalar_to_ground_pair_only=scalar,
                             same_parity_e1_to_e0=(dict(gap_eV=lower_same_parity,
                                 electric_E1='forbidden by parity',
                                 scalar_diagonal_sources='forbidden by B/C exchange parity at this anchor')
                                 if i==2 else None)))
    return dict(orbital_forms=len(ba),finite_q_quadrature=list(radial_angular),
                ground_energy_eV=float(b['energies'][0])*E0,
                ground_total_mass_eV=ground_R,
                ground_scalar_charge_dimensionless=(source_map.T@(-b['V'][:,0,0])*E0*1e-12).tolist(),
                breakup_threshold_eV=float(b['threshold'])*E0,
                additional_odd_Ritz_levels_below_two_body_breakup_eV=(
                    E0*b['odd_energies'][b['odd_energies']<b['threshold']]
                ).tolist(),
                # Ritz values alone below exact threshold are variational existence
                # diagnostics, not full eigenvectors/continuum convergence.
                physical_dark_effective_dlogZ_mapping_times_TeV=source_map.tolist(),
                inferred_bare_ordinary_dlogZ_times_TeV=dEm.tolist(),rates=branches)


def run():
    al_anchor=physical_anchor(); label='II_rank2_eta_1'; eta=1.; c=Fraction(1,100)
    W,j=calibrated_portal(1,c)
    eps=j['epsilon_vector'][0]
    Q=np.asarray(j['bare_current_matrix_dimensionless'])[2:,1:]
    Q[:,0]/=np.sqrt(1-eps*eps)
    np.testing.assert_allclose(Q@Q.T,np.asarray(W,dtype=float)[2:,2:],atol=2e-13)
    ba=stage4_control.basis_bank(label,eta,80,329)
    rs=[channel_rows(ba[:2*n],Q,eps,al_anchor,q) for n,q in ((40,(14,10)),(60,(18,14)),(80,(21,17)))]
    latest=rs[-1]['rates']; coarse=rs[-2]['rates']
    error=[]
    for a,b in zip(latest,coarse):
        rel=lambda A,B:abs(A-B)/max(1e-300,abs(A))
        print('Radiative',a['state'],a['gap_to_ground_eV'],a['massless_E1_to_ground']['inclusive_gamma_s_inverse'],
              [z['rate_s_inverse'] for z in a['scalar_to_ground_pair_only']],flush=True)
        error.append(dict(branch=a['state'],gap_relative=rel(a['gap_to_ground_eV'],b['gap_to_ground_eV']),
                          E1_partial_relative=rel(a['massless_E1_to_ground']['inclusive_gamma_s_inverse'],
                                                 b['massless_E1_to_ground']['inclusive_gamma_s_inverse']),
                          scalar_pair_only_relative=[rel(x['rate_s_inverse'],y['rate_s_inverse']) for x,y in zip(
                                a['scalar_to_ground_pair_only'],b['scalar_to_ground_pair_only'])]))
    return dict(
        anchor="eta=1, equal me, alpha1=alphaEM, c=.01 aligned A, canonical scalar K identity, input slopes as specified.",
        method="Common gauge Gram diagonalized in stage5 Ritz basis with tiny c^2 term retained; E1 leading length-gauge to g, exact recoil kinematics and phase-space Jacobian (not all relativistic terms); scalar same-anchor finite-k odd cross-electric field pair source recomputed, contracted with matched dlogZ.",
        radiation_scope="Only selected direct to-ground partial channels, no E2/M1/multiquanta, nonradiative, ambient conditions, self scalar transition operators, mass-renormalized scalar sources, or total lifetime. Ordinary-current direction denotes invariant projection along actual p/e current, not arbitrary gauge-basis identification.",
        scalar_formula="dΓ/dΩ=k E_f/(8π² M_i)|S(q,Ω)|²; for L=1,m=0→L=0 use angular average |S_z|²/3. If m_scalar>=Δ there is no positive phase space.",
        uncertainty="Difference across Ritz basis/form-factor ladder; missing EFT operators may change tiny pair-only scalar contributions. Additional bound-level candidates in odd subspace are not a continuum convergence or control-fidelity check.",
        portal=j,basis_ladder=rs,refinement=error)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=CONTROL/'radiative_channels.json')
    a=p.parse_args()
    emit(a.output,run())

if __name__=='__main__':
    main()
