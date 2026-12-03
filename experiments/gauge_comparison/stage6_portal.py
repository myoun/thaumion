"""Stage VI A&B: computed operating-point control and two-scalar low-energy outputs.

The common anchor uses a free two-scalar linear propagator at fixed sampled
source/receiver points. The drive solves on the same quantum initial state and
both nonzero pulse knobs, then differentiates the actual end-of-pulse source.
Static transport does not model finite-time sensing or absorption of radiation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
from scipy.constants import hbar, c, e, h, G, physical_constants
from scipy.linalg import eigh
from scipy.integrate import solve_ivp

from . import stage3_response as s3
from . import stage4_control as s4
from . import stage5_sources as s5
from .stage2_svm import CoulombCG

ROOT=Path(__file__).resolve().parents[2]
PORT=Path("results/gauge_comparison/portals")
FIG=Path("results/gauge_comparison/figures")
ANCHOR="stage6_common_electron_alphaEM_eta1_two_scalars"
ME=510998.95
MP=938272088.16
MN=939565420.52
ALPHA=1/137.035999177
E0=ME*ALPHA**2
L0=1/(ME*ALPHA)
HBARC=hbar*c/e
HBAR=hbar/e
HEV=h/e
GN=G*e**2/(hbar*c**5)  # natural-unit Newton constant in eV^-2
MASS_SCALAR=np.array([1.e-6,3.e-6])
A_IR=np.array([1.,.2])*1.e-12
L_IR=np.array([.15,1.])*1.e-12
MANA_DLN_Z=np.eye(2)*1.e-12
R0=1.e-6
U0=np.array([.52,.44])
DURATION=72.
ANCHOR_CASE=("II_rank2_eta_1",1.)
MODELS=s4.CASES
PDG_H=13.598434599702
CP_DD=.63e6
CN_DD=-.13e6
SIGMA=(41.9+30)*1.e6
DME=np.zeros(2)
STAGE5=Path("results/gauge_comparison/emergent_properties/stage5_state_sources.json")


def as_plain(obj):
    if isinstance(obj,np.ndarray):
        return obj.tolist()
    if isinstance(obj,np.generic):
        return obj.item()
    raise TypeError(type(obj))


def write(root,name,obj):
    path=root/PORT/name
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=as_plain)+'\n')
    tmp.replace(path)


def anchor():
    return dict(identifier=ANCHOR,candidate=ANCHOR_CASE[0],eta=1.,mass_A_B_C_eV=[ME]*3,
                alpha_1=ALPHA,alpha_em=ALPHA,declared_kinetic_leakage_c=.01,mana_Coulomb_spectra_retained_at_leading_c0=True,natural_energy_unit_eV=E0,natural_length_unit_m=L0*HBARC,
                natural_time_unit_s=HBAR/E0,scalar_mass_eV=MASS_SCALAR,scalar_K=np.eye(2),
                mana_ln_Z_derivative_per_eV=MANA_DLN_Z,sm_IR_dln_alpha_per_eV=A_IR,
                sm_IR_dln_Lambda3_per_eV=L_IR,
                quantities_held_fixed="RG invariant quark masses, IR electron mass, Higgs vev, spin-2 Planck mass.",
                observation_radius_m=R0,
                coordinates="Einstein-frame natural units, canonically normalized scalars at vacuum. Field phi has eV units.")


def scalar_green(distance_m,K,m2,omega_eV=0.):
    dist=distance_m/HBARC
    if dist<=0:
        raise ValueError('point source requires nonzero separation')
    K=np.asarray(K,float);m2=np.asarray(m2,float)
    if not (np.allclose(K,K.T) and np.allclose(m2,m2.T)):
        raise ValueError('K and M² must be symmetric')
    ek,uk=eigh(K)
    if ek.min()<=0:
        raise ValueError('ghost in scalar K')
    inv=(uk/np.sqrt(ek))@uk.T
    ms,p=eigh(inv@m2@inv)
    if ms.min()<0:
        raise ValueError('tachyon in canonical M²')
    if omega_eV==0:
        z=np.exp(-np.sqrt(ms)*dist)
    else:
        k=np.sqrt(complex(omega_eV**2,0.)-ms)
        z=np.exp(1j*np.sign(omega_eV)*k.real*dist-k.imag*dist)
    return ((inv@p*z)@p.T@inv)/(4*np.pi*dist)


def summary_singular(A,rtol=1.e-8,atol=0.):
    A=np.asarray(A)
    s=np.linalg.svd(A,compute_uv=False)
    scale=float(s[0]) if len(s) else 0.
    rk=int(np.sum(s>max(atol,rtol*scale)))
    return dict(singular_values=s.tolist(),numerical_rank=rk,
                relative_rank_cutoff=rtol,absolute_rank_cutoff=atol,
                condition_number=float(s[0]/s[-1]) if rk==min(A.shape) and s[-1]>0 else None)


def _scalar_kin_op(model,forms,charges):
    """Build canonical channel V matrices for L2 using the independent analytic quadrupole kernel."""
    dshape=(model.n-1,charges.shape[1])
    zero=CoulombCG((0,1,2),model.mass_species,np.zeros((3,3)))
    S,T,_,_=s4.quadrupole_blocks(zero,forms,np.zeros(dshape))
    Vs=[]
    for q in charges.T:
        mm=CoulombCG((0,1,2),model.mass_species,np.outer(q,q))
        _,H,_,_=s4.quadrupole_blocks(mm,forms,np.zeros(dshape))
        Vs.append(H-T)
    E,U,_=s3.metric_solve(T+sum(Vs),S)
    return E,U,np.array(Vs)


def full_network(label,eta,pairs,seed=329,cut=13.,with_L2=True,major_pairs=None):
    q,v=s3.gauge_terms(label,eta)
    mass=(1.,1.,1.)
    b=s4.basis_bank(label,eta,max(pairs,major_pairs or pairs),seed)[:2*pairs]
    c4=s4.diagonalize(label,eta,0.,b,rank2=with_L2)
    nc=q.shape[1]
    bright=s4.bright_ref(c4,nc,allow_unverified=False)
    model=CoulombCG((0,1,2),mass,v)
    SS,PS,T0,T1,V0,V1,_=s5.channel_matrices(b,(0,1,2),mass,q)
    # L2 basis eigenvectors must be in the same phase convention as d12.
    if with_L2:
        d=s3.charged_dipole((0,1,2),mass,q)
        Sd,Hd,DPQ,_=s4.quadrupole_blocks(model,b,d)
        Ed,Ud,_=s3.metric_solve(Hd,Sd)
        np.testing.assert_allclose(c4['Ed'],Ed,rtol=1.e-10,atol=5.e-9)
        zero=CoulombCG((0,1,2),mass,np.zeros((3,3)))
        _,T2,_,_=s4.quadrupole_blocks(zero,b,np.zeros_like(d))
        V2=[]
        for charge in q.T:
            mm=CoulombCG((0,1,2),mass,np.outer(charge,charge))
            _,H2,_,_=s4.quadrupole_blocks(mm,b,np.zeros_like(d))
            V2.append(H2-T2)
    else:
        Ud=None; V2=None
    net=s4.network(c4,cut,L=(0,1,2) if with_L2 else (0,1))
    D=net['D']
    S=np.zeros_like(D)
    even=net['angular']==0; odd=net['angular']==1; high=net['angular']==2
    for shell,U,V in ((even,c4['U0'],V0),(odd,c4['Up'],V1),(high,Ud,V2)):
        if not any(shell):
            continue
        idx=net['index'][shell]
        X=U[:,idx]
        mat=-np.einsum('ia,cij,jb->cab',X,V,X,optimize=True)
        k=np.flatnonzero(shell)
        S[np.ix_(np.arange(nc),k,k)]=(mat+mat.swapaxes(-1,-2))*.5
    target=[s4.locate(net,i) for i in bright]
    return net|dict(S=S,targets=target,label=label,eta=eta,pairs=pairs,seed=seed,
                    state_breakup_gap_Ritz=float(c4['threshold']-c4['E0'][0]))


def baseline_knobs(net):
    ix=net['targets']
    return np.array([net['e'][t] for t in ix]), np.array([abs(net['D'][a,0,t]) for a,t in enumerate(ix)])


def row_measured(net,u,dt,drive=None,source_time_samples=None):
    freqs,dips=baseline_knobs(net) if drive is None else drive
    drive_amp=4*np.asarray(u)/(DURATION*dips)
    raw=s4.propagator(net,[s4.drivespec(a,float(drive_amp[a]),float(freqs[a]),DURATION,0.)
                          for a in range(len(u))],dt)
    z,work=raw
    S=net['S']
    source=np.real(np.einsum('i,aij,j->a',z.conj(),S,z,optimize=True))
    pop=abs(z)**2
    diag=np.diagonal(S,axis1=1,axis2=2)@pop
    G=S[:,0,0]
    targets=np.asarray(net['targets'])
    only=G+(S[:,targets,targets]-G[:,None])@pop[targets]
    flux=np.array(work['fluences'])*(E0/(np.sqrt(4*np.pi*ALPHA)*L0))**2/E0
    out=dict(knobs=np.asarray(u).tolist(),actual_source=source.tolist(),source_difference=(source-G).tolist(),
             diagonal_all_Ritz_source=diag.tolist(),only_bright_population_model=only.tolist(),
             coherence_component=(source-diag).tolist(),bright_target_populations=pop[targets].tolist(),
             ground_population=float(pop[0]),other_population=float(max(0,1-pop[targets].sum()-pop[0])),
             continuum_pseudostate_population=work['continuum_pseudostate_population'],
             internal_energy_eV=E0*work['final_internal_energy'],field_work_eV=E0*work['mean_work'],
             work_discrepancy_eV=E0*work['energy_work_discrepancy'],
             fluence_proxy_eV_cubed=flux.tolist(),canonical_peak_field_eV2=drive_amp*(E0/(np.sqrt(4*np.pi*ALPHA)*L0)),
             free_norm_error=work['max_norm_error'])
    if source_time_samples is not None:
        frozen=np.diagonal(S,axis1=1,axis2=2)@pop
        q=[]
        for t in source_time_samples:
            zf=z*np.exp(-1j*net['e']*t)
            q.append(np.real(np.einsum('i,aij,j->a',zf.conj(),S,zf,optimize=True)).tolist())
        out['source_free_time_samples']={'t_after_drive_in_HBAR_over_E0':source_time_samples,'value':q,
                                         'infinite_time_diagonal_if_nondegenerate':frozen.tolist()}
    return out


def source_jacobian(net,u,step,dt,drive=None):
    u=np.asarray(u,dtype=float)
    center=row_measured(net,u,dt,drive,[0.,2.,4.,8.,16.,32.])
    de=np.eye(len(u))*step
    rows=[];full=[];diagonal=[];bright=[];population=[];work=[]
    for j,x in enumerate(de):
        P,M=[row_measured(net,v,dt,drive) for v in (u+x,u-x)]
        rows.append(dict(input_index=j,positive=P,negative=M))
        extract=lambda name:(np.array(P[name])-M[name])/(2*step)
        full.append(extract('actual_source'));diagonal.append(extract('diagonal_all_Ritz_source'))
        bright.append(extract('only_bright_population_model'));population.append(extract('bright_target_populations'))
        work.append(float(extract('field_work_eV')))
    J=np.asarray(full).T
    return dict(J_channel_source_per_knob=J,diagonal_population_J=np.asarray(diagonal).T,
                bright_only_population_J=np.asarray(bright).T,
                endogenous_population_J=np.asarray(population).T,work_derivative_eV=work,
                source_svd=summary_singular(J),step=step,dt=dt,sampled_trajectories=rows,working_state=center,
                pairs=net['pairs'],seed=net['seed'],states_retained=net['counts'],
                calibrated_drive_carrier_and_abs_d=baseline_knobs(net) if drive is None else drive)


def alpha_s_lambdas(alpha6,mu,heavy):
    """One-loop Lambda recursion, continuity of alpha across fixed heavy thresholds."""
    b=lambda n:11.-2*n/3
    arr=[mu*np.exp(-2*np.pi/(b(6)*alpha6))]
    for n,mu_i in zip((6,5,4),heavy):
        L=arr[-1]
        arr.append(np.exp((b(n)*np.log(L)+(b(n-1)-b(n))*np.log(mu_i))/b(n-1)))
    return np.array(arr)


def qcd_ir():
    mu=1.e12
    masses=np.array([172.76e9,4.18e9,1.27e9])  # fixed proxy thresholds
    Ltarget=.332e9
    from scipy.optimize import brentq
    a6=float(brentq(lambda a:alpha_s_lambdas(a,mu,masses)[-1]/Ltarget-1,.02,.3))
    dz=-9*a6/(2*np.pi)*L_IR
    sigp=SIGMA-(MN-MP-(CN_DD-CP_DD))/2
    sign=SIGMA+(MN-MP-(CN_DD-CP_DD))/2
    mprimep=(MP-sigp)*L_IR+CP_DD*A_IR
    mprimen=(MN-sign)*L_IR+CN_DD*A_IR
    bp=.717e6*6*(6-1)/12**(1/3)
    return dict(reference_scale_eV=mu,anchor_Lambda3_calibration_eV=Ltarget,calibrated_alpha_s6_UV_LO=a6,
                adjusted_UV_dln_ZG_per_eV=dz,computed_Lambda_nf_6543_eV=alpha_s_lambdas(a6,mu,masses),
                matched_dln_Lambda3_per_eV=L_IR,threshold_M_t_b_c_eV=masses,heavy_threshold_slope_assumed_fixed=True,
                sigma_isoscalar_terms_MeV=[41.9,30],sigma_isoscalar_reported_approx_uncertainty_MeV=[8.1,17],
                proton_neutron_isospin_sigma_benchmark_eV=[sigp,sign],qed_Cp_Cn_eV=[CP_DD,CN_DD],
                proton_mass_eV=MP,neutron_mass_eV=MN,
                proton_mass_derivative=mprimep,neutron_mass_derivative=mprimen,
                proton_log_mass_derivative=mprimep/MP,neutron_log_mass_derivative=mprimen/MN,
                splitting_eV=MN-MP,splitting_derivative=mprimen-mprimep,
                carbon12_EM_Coulomb_unbinding_eV=bp,carbon12_EM_part_binding_energy_derivative=-bp*A_IR,
                references=dict(Damour_Donoghue="https://arxiv.org/abs/1007.2792",sigma_terms="https://arxiv.org/abs/2412.01535",
                                QCD_QED_separation_example="https://arxiv.org/abs/1406.4088"),
                note="Leading trace-anomaly and quark-mass sigma matching in a chosen QCD/QED split. Light sigma isovector correction matched to observed splitting after convention Cp,Cn, not independent lattice sigma data. Nuclear binding output is only SEMF electromagnetic part; QCD binding response not calculated.")


def hydrogen_ir(qcd):
    dp=np.array(qcd['proton_log_mass_derivative'])
    mu=ME*MP/(ME+MP);dmu=(ME*dp+MP*DME)/(MP+ME)
    H=0.5*mu*ALPHA**2
    optical=.75*H
    fs=mu*ALPHA**4/32
    em=2*A_IR+dmu
    dH=(qcd['proton_mass_derivative']+ME*DME-H*em)
    mass=ME+MP-H
    return dict(mass_H_eV=mass,H_scalar_charge_dimensionless=dH,hydrogen_log_mass_derivative=dH/mass,
                mu_eV=mu,reduced_mass_dln_per_eV=dmu,A0_m=HBARC/(mu*ALPHA),
                binding_eV=H,reference_observed_binding_eV=PDG_H,
                transition_1s2s_eV=optical,transition_1s2s_Hz=optical/HEV,transition_1s2s_dln_per_eV=em,
                transition_2s3s_eV=(5/36)*H,coarse_transition_ratio_1s2s_to_2s3s=27/5,
                coarse_ratio_dln_per_eV=np.zeros(2),
                fine_structure_2P_splitting_eV=fs,fine_structure_to_optical_ratio_dln_per_eV=2*A_IR,
                polarizability_canonical_eV_neg3=4*np.pi*4.5/(mu*ALPHA)**3,
                polarizability_dln_per_eV=-3*(dmu+A_IR),
                note="Fixed electron mass; leading finite-proton-mass nonrelativistic optical/binding model and leading fine structure; no Lamb shift, radiative corrections or actual photon output.")


def transfer(J,source_map,out,K,m2,distance):
    propagator=scalar_green(distance,K,m2)
    J=np.asarray(J,float)
    C=np.asarray(source_map,float)
    W=np.asarray(out,float)
    T=-propagator@C
    full=W@T@J
    s=summary_singular(full)
    return dict(distance_m=distance,input_to_source_operator=J,
                source_operator_to_scalar_charge=C,
                delta_scalar_per_delta_scalar_charge=-propagator,
                source_operator_to_scalar_field=T,
                scalar_field_to_output=W,total_transfer=full,
                **s)


def qcd_em_tradeoffs(qcd,em,max_theta=1.e-4):
    """Finite background parameter checks; theta=phi/TeV by components."""
    Luv=qcd['reference_scale_eV']
    a6=qcd['calibrated_alpha_s6_UV_LO']
    Dz=qcd['adjusted_UV_dln_ZG_per_eV']*1.e12
    heavy=qcd['threshold_M_t_b_c_eV']
    def obs(th):
        alpha=ALPHA*np.exp(A_IR@th*1.e12)
        r0=qcd['anchor_Lambda3_calibration_eV']
        z=np.exp(Dz@th)
        ab=a6/z
        Lam=alpha_s_lambdas(ab,Luv,heavy)[-1]
        sigp,sign=qcd['proton_neutron_isospin_sigma_benchmark_eV']
        mp=sigp+(MP-sigp-CP_DD)*(Lam/r0)+CP_DD*(Lam/r0)*(alpha/ALPHA)
        mn=sign+(MN-sign-CN_DD)*(Lam/r0)+CN_DD*(Lam/r0)*(alpha/ALPHA)
        mu=ME*mp/(ME+mp)
        bind=.5*mu*alpha**2
        return np.array([np.log(alpha),np.log(Lam/ME),np.log(mp/ME),np.log(mn/ME),
                         np.log((.75*bind)/ME),np.log((mp+ME-bind)/ME)])
    numerical=np.stack([(obs(d)-obs(-d))/(2*max_theta)*1.e-12
                        for d in np.eye(2)*max_theta],axis=1)
    ref=np.stack([A_IR,L_IR,qcd['proton_log_mass_derivative'],qcd['neutron_log_mass_derivative'],
                    em['transition_1s2s_dln_per_eV'],em['hydrogen_log_mass_derivative']])
    np.testing.assert_allclose(numerical,ref,atol=1.e-20,rtol=1.e-8)
    return dict(rows=['ln_alpha','ln_Lambda3_over_me','ln_mp_over_me','ln_mn_over_me','ln_omegaH_over_me','ln_mH_over_me'],
                background_step_phi_over_TeV=max_theta,analytic_per_eV=ref,central_difference_per_eV=numerical,
                maximum_abs_error_per_eV=float(np.max(abs(ref-numerical))))


def gravity(q,em,source_energy_eV,probe_distances):
    h=np.asarray(em['H_scalar_charge_dimensionless'])
    q=np.asarray(q)
    rows=[]
    for rr in probe_distances:
        r=rr/HBARC
        Y=np.exp(-r*MASS_SCALAR)/(4*np.pi*r)
        dphi=Y*(MASS_SCALAR+1/r)*q
        a_scalar_ev=-(h@dphi)/em['mass_H_eV']
        potential= -GN*source_energy_eV/r
        a_grav_ev= -GN*source_energy_eV/r**2
        rows.append(dict(distance_m=rr,scalar_field_delta_eV=-Y*q,
            scalar_field_gradient_radial_eV2=dphi,scalar_acceleration_H_m_per_s2=a_scalar_ev*c*c/HBARC,
            spin2_newtonian_potential_dimensionless=potential,spin2_g00_perturbation=2*potential,
            spin2_radial_acceleration_m_per_s2=a_grav_ev*c*c/HBARC,
            spin2_radial_tidal_rate_per_s2=(2*GN*source_energy_eV/r**3)*c*c/HBARC**2,
            signed_scalar_over_spin2_acceleration=a_scalar_ev/a_grav_ev if a_grav_ev else None))
    return dict(common_anchor=ANCHOR,spin2_G_N_natural_eV_neg2=GN,fixed_F_jordan=True,
            scalar_acceleration_not_curvature=True,ln_Gtensor_me_squared_derivative_per_eV=np.zeros(2),
            Einstein_frame_kinetic_condition="F>0 and K_E=(M_Pl²/F)K + (3/2)M_Pl²(grad F)(grad F)^T/F² positive. Anchor fixes F=M_Pl².",
            caveat="State-difference acceleration in a held point-source comparison; tensor curvature estimate from internal-energy difference only, not from driven-source support and full scalar stress. Not a full metric solution or measurement.",
            rows=rows)


def weak_demo(field):
    GF=1.1663787e-23
    v=1/np.sqrt(np.sqrt(2)*GF)
    return dict(common_anchor=ANCHOR,GF_eV_neg2=GF,vev_v_from_tree_matching_eV=v,
                ln_GF_me_squared_dln_per_eV=np.zeros(2),weak_gauge_only_cancels_tree_low_energy=True,
                formula="Tree G_F/sqrt(2)=g_2²/(8M_W²)=1/(2v²) for M_W=g_2 v/2 and appropriate weak charge normalization. Thus d ln(G_F m_e²)=−2 d ln v+2 d ln m_e.",
                low_energy_formula_result=np.zeros(len(field)),
                excluded="No weak process lifetime prediction; QCD/EM changes in reaction Q-values are not direct weak coupling changes. Higgs slope zero at common anchor.")


def source_scan(net,drive,center,step,dt):
    ref=center['working_state']
    u=np.asarray(ref['knobs'])
    linear=center['J_channel_source_per_knob']
    probes=[]
    for s,t in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1)):
        dv=step*np.array([s,t])
        r=row_measured(net,u+dv,dt,drive)
        now=np.array(r['actual_source'])
        approx=np.asarray(ref['actual_source'])+linear@dv
        probes.append(dict(knob_offset=dv,measured=r,predicted_linear_source=approx,
                           absolute_source_error=float(np.linalg.norm(now-approx))))
    return probes


def validation_network(net,primary,primary_freq,dt=.04):
    fixed=source_jacobian(net,U0,.005,dt,primary_freq)
    retuned=source_jacobian(net,U0,.005,dt,None)
    J=np.asarray(primary['J_channel_source_per_knob'])
    def mark(a):
        x=np.asarray(a['J_channel_source_per_knob'])
        return a|dict(relative_to_primary_matrix_Frobenius=float(np.linalg.norm(x-J)/np.linalg.norm(J)))
    return dict(pairs=net['pairs'],seed=net['seed'],held_carriers=mark(fixed),retuned_each_basis=mark(retuned))


def load_case(root,model=ANCHOR_CASE[0]):
    db=json.loads((root/STAGE5).read_text())
    return next(c for c in db['cases'] if c['candidate']==model and c['seed']==329 and c['mass_by_species']==[1.,1.,1.])


def s5_sources(root):
    ret=[]
    for name,_ in MODELS:
        b=load_case(root,name)
        l=b['three_level']
        G=np.array(l['scalar_source_matrices'])
        s=np.diagonal(G,axis1=1,axis2=2).T
        contrast=s[1:]-s[0]
        I=np.eye(len(s[0]),2)*1e-12
        expect=E0*s@I
        ret.append(dict(candidate=name,eta=b['eta'],masses_eV=[ME]*3,energy_reference_eV=E0,
                    inferred_alpha_1_at_fixed_pair_normalization=ALPHA*(b['potential_parameters']['weighted_gauge_charges'][0][0]/2)**2,
                    state_labels=l['state_labels'],energies_unshifted_eV=E0*np.asarray(l['energies']),
                    scalar_operator_charge=E0*np.einsum('ak,aij->kij',I,G),
                    scalar_state_charge=expect,change_from_ground=expect[1:]-expect[0],
                    underlying_source_rank=summary_singular(contrast)))
    return dict(shared_anchor=anchor(),source_sign="Q=dH_m/dphi. With H_int=+Q phi, scalar EOM has RHS −Q, giving phi=−GQ.",
                retained="Fixed renormalized constituent masses; only Stage V Coulomb-pair operators. Self energies, scalar variations of constituent mass, loops and separate direct kinetic leakage excluded. Stage-V renormalized spectra kept at leading O(c^0), O(c²) corrections at declared c=.01 ignored.",
                comparison_normalization="Non-anchor candidates use the Stage V equal deepest-pair normalization and common E0 rather than fixed alpha1. Treat comparisons as rank controls, not identical microscopic parameter sets.",
                cases=ret)


def main_results(root,workers=1,quick=False):
    t0=time.monotonic()
    qcd=qcd_ir(); em=hydrogen_ir(qcd); matching=qcd_em_tradeoffs(qcd,em)
    A=np.stack([A_IR,L_IR-DME])
    Tmass=np.diag(MASS_SCALAR**2)
    write(root,'multiscalar_sources.json',s5_sources(root))
    label,eta=ANCHOR_CASE
    print("start full response",file=sys.stderr,flush=True)
    pairs=96 if quick else 120
    net=full_network(label,eta,pairs,major_pairs=pairs)
    drive=baseline_knobs(net)
    primary=source_jacobian(net,U0,.005,.04,drive)
    half=source_jacobian(net,U0,.0025,.02,drive)
    print('computed anchor jacobian:',half['J_channel_source_per_knob'],file=sys.stderr,flush=True)
    compare=[]
    for n,seed,cut,l2 in ((64,329,13.,True),(96,1171,13.,True),(pairs,329,18.,True),(pairs,329,13.,False)) if not quick else ((64,329,13.,True),):
        b=full_network(label,eta,n,seed,cut,l2,major_pairs=pairs)
        compare.append(dict(energy_cutoff_E0=cut,kept_L2=l2,**validation_network(b,half,drive)))
        print("refinement",n,seed,cut,l2,file=sys.stderr,flush=True)
    measured=source_scan(net,drive,half,.08,.04)
    J=np.asarray(half['J_channel_source_per_knob'])
    ccase=MANA_DLN_Z.T*E0
    A_short=np.stack([A_IR,L_IR])
    distances=[R0,1.e-3,.01,.10,.30,1.]
    base_map={ 'II_two_scalar':[J,ccase,A_short,np.eye(2),Tmass],
                      'II_one_scalar':[J,np.array([[1.,.4]])*E0*1.e-12,A_short[:,0:1],np.eye(1),Tmass[:1,:1]] }
    I=s4.CASES[0]
    icase=full_network(*I,64,with_L2=False)
    iresp=source_jacobian(icase,U0[:1],.005,.04)
    icj=np.asarray(iresp['J_channel_source_per_knob'])
    base_map['I_one_scalar']=[icj,np.ones((1,1))*E0*1.e-12,A_short[:,:1],np.eye(1),Tmass[:1,:1]]
    base_map['I_two_scalar']=[icj,np.array([[1.],[.4]])*E0*1.e-12,A_short,np.eye(2),Tmass]
    tilt=.28; rot=np.array([[np.cos(tilt),-np.sin(tilt)],[np.sin(tilt),np.cos(tilt)]])
    Km=np.array([[1.,.16],[.16,1.10]])
    w,v=eigh(Km); sq=(v*np.sqrt(w))@v.T
    Mm=sq@rot@Tmass@rot.T@sq
    base_map['II_two_scalar_mixed_K_M2']=[J,ccase,A_short,Km,Mm]
    records=[]
    for name,(jx,sc,o,K,m2) in base_map.items():
        rec= [transfer(jx,sc,o,K,m2,distance) for distance in (distances if name.startswith('II_two_scalar') else [R0])]
        records.append(dict(structure=name,K=K,mass_squared_matrix_eV2=m2,positive_eigenvalues_K=eigh(K)[0],
                            canonical_mass_squared_eV2=eigh(m2,K)[0],rows=rec))
    row=half['working_state']
    delta_charge=ccase@row['source_difference']
    E_work=row['field_work_eV']
    dist=R0/HBARC
    phi=-scalar_green(R0,np.eye(2),Tmass)@delta_charge
    probe_phi_H=-scalar_green(R0,np.eye(2),Tmass)@em['H_scalar_charge_dimensionless']
    Q_op=E0*1.e-12*net['S']
    Hbias=np.einsum('a,aij->ij',probe_phi_H,Q_op,optimize=True)
    bias_norm=float(np.linalg.norm(Hbias,2))
    mana_extent=15*L0*HBARC  # representative domain for low-field/local-power bound, not physical particle size claim
    self_phi_cut=-scalar_green(mana_extent,np.eye(2),Tmass)@delta_charge
    # Estimated *change* at a declared finite smoothing radius; no point self term.
    self_bias=float(np.linalg.norm(np.einsum('a,aij->ij',self_phi_cut,Q_op),2))
    ytot=A@phi
    full=np.asarray(records[0]['rows'][0]['total_transfer'])
    outs=np.vstack([A,em['transition_1s2s_dln_per_eV'],qcd['proton_log_mass_derivative'],qcd['neutron_log_mass_derivative']])
    exact_output_j=outs@(-scalar_green(R0,np.eye(2),Tmass)@ccase)@J
    pinv=np.linalg.pinv(full)
    rownorm=np.linalg.norm(full,axis=1)
    direction_tests=[]
    for a in range(2):
        wanted=np.eye(2)[a]*rownorm[a]*.035
        du=pinv@wanted
        r=row_measured(net,U0+du,.04,drive)
        actual=A@(-scalar_green(R0,np.eye(2),Tmass)@ccase)@(np.asarray(r['actual_source'])-row['actual_source'])
        direction_tests.append(dict(attempted_pure_output_index=a,input_offset=du,wanted_linear_delta=wanted,
                                    sampled_nonlinear_delta=actual,state=r,
                                    off_target_to_target_absolute_ratio=float(abs(actual[1-a]/actual[a]))))
    resid=np.asarray(half['J_channel_source_per_knob'])-primary['J_channel_source_per_knob']
    phase=dict(anchor=anchor(),procedure="Both knobs are nonzero simultaneous classical carrier amplitudes scaled by calibrated pulse area. Columns are symmetric differences of fully propagated L=0,1,2 Ritz states from the same ground state, same stop time, same carrier phases. Source expectations include all retained Ritz states, including coherences of equal L. No use of separate population columns as a Jacobian.",
        c_parameter_convention="Leading c^0 pure mana control spectra reused at declared c=.01, neglecting O(c²) Gram shifts unless independently matched. Direct kinetic input leakage deliberately not included. Same calculation is exact within the projected c=0 model.",
        input_reference=np.asarray(U0),duration_inverse_E0=DURATION,duration_s=DURATION*HBAR/E0,
        output_order=['ln_alpha_em','ln_Lambda3_over_me'],selected=half,
        step_time_validation_primary=primary,
        step_time_matrix_difference_absolute=float(np.linalg.norm(resid)),
        step_time_matrix_difference_relative=float(np.linalg.norm(resid)/np.linalg.norm(J)),
        refinements=compare,single_gauge_actual_source_control=iresp,nearby_joint_knob_sweep=measured,
        mixed_structures=records,rank_control_normalization="I uses Stage V equal deepest pair and same E0, not same alpha1 as II. I has one independently selected drive in this test; no rank-1 theorem for all hypothetical I control protocols.",
        output_rows_order_additional=["ln_alpha_em","ln_Lambda3_over_me","ln_omega_H_over_me","ln_mp_over_me","ln_mn_over_me"],
        additional_output_J_at_R0=exact_output_j,pure_direction_local_tests=direction_tests,
        driven_source_difference_dimless=delta_charge,driven_scalar_field_at_receiver_eV=phi,
        output_from_ground_to_working_point=ytot,source_work_eV=E_work,
        propagation_note="Static conditional separated-source response while stated quantum source expectation is sampled or sustained. Fields causal, not instantaneous during the fs pulse, and no receiver absorption model.",
        hydrogen_backreaction=dict(static_probe_phi_on_mana_eV=probe_phi_H,
         spectral_norm_mana_bias_eV=bias_norm,relative_to_minimum_bright_gap=bias_norm/(E0*min(drive[0])),
         smoothing_radius_m=mana_extent,state_change_scalar_self_bias_bound_eV=self_bias,
         note="Linear source Green function with optional fixed receiver bias bound; no time-retarded self-consistent nonlinear evolution."),
        no_direct_gauge_to_sm_kinetic_transfer_calculated=True,wall_total_s=time.monotonic()-t0)
    write(root,'common_operating_point_response.json',phase)
    em.update(common_anchor=ANCHOR,probe_phi_eV=phi,H_optical_shift_Hz=em['transition_1s2s_Hz']*float(em['transition_1s2s_dln_per_eV']@phi),
              fractional_alpha_shift=float(A_IR@phi),fractional_H_optical_shift=float(em['transition_1s2s_dln_per_eV']@phi),
              H_binding_energy_shift_eV=em['binding_eV']*float(em['transition_1s2s_dln_per_eV']@phi),
              polarization_fractional_shift=float(em['polarizability_dln_per_eV']@phi),
              fine_to_coarse_fractional_ratio_shift=float(em['fine_structure_to_optical_ratio_dln_per_eV']@phi),
              fractional_1s2s_per_knob=exact_output_j[2],no_photon_generation_claim=True)
    qcd.update(common_anchor=ANCHOR,probe_phi_eV=phi,finite_difference_matching_check=matching,
               fractional_Lambda3_shift=float(L_IR@phi),absolute_Lambda3_shift_eV=qcd['anchor_Lambda3_calibration_eV']*float(L_IR@phi),
               proton_mass_shift_eV=float(qcd['proton_mass_derivative']@phi),
               neutron_mass_shift_eV=float(qcd['neutron_mass_derivative']@phi),
               n_p_splitting_shift_eV=float(qcd['splitting_derivative']@phi),
               ln_Lambda3_over_me_J_per_knob=full[1],
               EFT_scope="Physical model matching at linear order; static response, not nuclear reactions or transmitted energy.")
    write(root,'electromagnetic_response.json',em)
    write(root,'strong_interaction_response.json',qcd)
    write(root,'weak_interaction_response.json',weak_demo(phi))
    write(root,'gravitational_response.json',gravity(delta_charge,em,row['internal_energy_eV'],distances))
    return phase


def near_degenerate(root,quick=False):
    from scipy.optimize import brentq,minimize_scalar
    label="II_near_crossing"
    ladder=(112,144) if quick else (112,152,192)
    rows=[]
    for seed,count in [(329,n) for n in ladder]+[(1171,ladder[-1])]:
        b=s4.basis_bank(label,.751,ladder[-1],seed)[:2*count]
        def gap(x):
            a,c=s5.parity_compare(x,b);return a['energy']-c['energy']
        eta0=brentq(gap,.70,.80,xtol=1e-8)
        a,z=s5.parity_compare(eta0,b)
        diff=np.asarray(a['source_vector'])-z['source_vector']
        rows.append(dict(seed=seed,form_pairs=count,eta_crossing_Ritz=eta0,
                         even_minus_odd_Ritz_E0=a['energy']-z['energy'],
                         split_slope_d_eta_E0=(gap(eta0+.001)-gap(eta0-.001))/.002,
                         parity_sources=[a,z],source_difference_E0=diff,sum_source_virial_residual_E0=float(sum(diff))))
        print('crossing',count,seed,eta0,diff,file=sys.stderr,flush=True)
        if seed==329 and count==ladder[-1]:
            best=(eta0,b,[a,z])
    eta0,b,r=best
    broken=[]
    for eps in (.015,.05):
        def avoided(x):
            Q,_=s3.gauge_terms(label,x)
            A,B,T0,T1,V0,V1,_=s5.channel_matrices(b,(0,1,2),(1.,1-eps,1+eps),Q)
            k,_,_=s3.metric_solve(T1+V1.sum(axis=0),B)
            return float(k[1]-k[0])
        opt=minimize_scalar(avoided,bounds=(eta0-.035,eta0+.035),method='bounded',options={'xatol':3e-7})
        broken.append(dict(mass_ratio=[1,1-eps,1+eps],eta_minimum=opt.x,
                           gap_minimum_Ritz_E0=opt.fun,approx_effective_offdiag_E0=opt.fun/2,
                           gap_at_symmetric_eta_E0=avoided(eta0)))
    Q,V=s3.gauge_terms(label,eta0)
    norm=(Q[0,0]/2)**2
    alpha0=ALPHA/norm; Ez=ME*alpha0**2
    dQ=Ez*1.e-12*(np.asarray(r[0]['source_vector'])-r[1]['source_vector'])
    T=110.; gaps=np.array([a['gap_Ritz'] for a in r])
    dip=np.array([abs(a['dipole_z'][i]) for i,a in enumerate(r)])
    D=np.zeros((2,3,3))
    D[0,0,1]=D[0,1,0]=dip[0];D[1,0,2]=D[1,2,0]=dip[1]
    net=dict(e=np.r_[0,gaps],D=D,angular=np.array([0,1,1]),above=np.zeros(3,dtype=bool))
    controls=[]
    for dt in (.035,.0175):
        f=s4.drivespec(0,2*np.pi/(dip[0]*T),gaps[0],T)
        g=s4.drivespec(1,2*np.pi/(dip[1]*T),gaps[1],T)
        zz,res=s4.propagator(net,[f],dt,init=[0,1,0])
        z,res2=s4.propagator(net,[g],dt,offset=T,init=zz)
        controls.append(dict(dt=dt,between_ground_pop=float(abs(zz[0])**2),final_e1_pop=float(abs(z[2])**2),
            first_half_work_eV=Ez*res['mean_work'],second_half_work_eV=Ez*res2['mean_work'],
            net_work_eV=Ez*(res['mean_work']+res2['mean_work']),first_fluence_proxy=res['fluences'],second_fluence_proxy=res2['fluences'],
            absolute_work_eV=Ez*(abs(res['mean_work'])+abs(res2['mean_work'])),total_time_s=2*T*HBAR/Ez))
    addr=s4.diagonalize(label,eta0+.0001,0.,b,rank2=True)
    idx=s4.bright_ref(addr,2)
    rad=[dict(k,target_channel=a,radiative_evaluation_eta=eta0+.0001,
              e1_only_lifetime_s=HBAR/(ME*alpha0**5*k['E1_sum_over_m0_alpha0_5']))
         for a,k in enumerate(s4.lower_radiation(addr,idx))]
    result=dict(anchor_variant="eta near crossing explicitly distinct from common eta=1. Alpha1 held fixed; physical alpha0 rescaled for Stage V pair normalization.",
                crossing=rows,broken_mass_avoided_crossing=broken,alpha0_variant=alpha0,energy_unit_variant_eV=Ez,
                uniform_scalar_drive_to_offdiagonal_exactly_zero_equal_mass=True,
                differential_scalar_charge_dimensionless=dQ,local_splitting_shift_eV_for_phi_1e8eV_channel0=float(dQ[0]*1.e8),
                driven_path='Restricted e0 -> g -> e1 with consecutive pi pulses. Direct E1 and uniform scalar cannot connect opposite reflection branches. Negative prescribed-field work is not captured radiation.',
                projected_control=controls,partial_E1_lifetimes=rad,
                caveat="Ritz numerical crossing is not exact eta; all scalar shifts linear; E1 partial into retained L0/L2; control is three-level only. External work per leg is not small merely because energies are nearly equal.")
    write(root,'near_degenerate_states.json',result)
    return result


def theory_notes(root):
    txt = """# Stage VI multiscalar theory

K is real symmetric positive definite. Require the canonical vacuum Hessian K^(-1/2) M² K^(-1/2) to be nonnegative. For the explicit anchored quadratic potential these checks imply no vacuum tachyon or kinetic ghost, not UV naturalness. For H_int=+Q phi the point-source field is phi(r)=-K^(-1/2) R diag(exp(-m_j r)/(4 pi r)) R^T K^(-1/2) Q. The retarded kernel uses exp(i r sqrt((omega+i0)^2−m_j^2)) with outgoing-wave/decaying branch; no full dynamical receiver was simulated here.

Scalars multiplying gauge-field strengths squared are gauge/Lorentz-invariant kinetic coefficients, not duplicate free terms. Electroweak-invariant hypercharge and weak kinetic terms can match the low-energy photon slope after symmetry breaking, but that slope is specified rather than derived from a unique UV theory. TeV suppression is well above the Coulomb energies; scalar masses near micro-eV may need protection against UV-sensitive radiative corrections, and no symmetry/counterterm UV model is adopted. Renormalized mana masses are fixed; common drive uses the leading c^0 pure-mana spectral model for declared c=.01, not an exact O(c²) resettlement, and no separate direct gauge mixing signal is counted.

A local actuator rank depends on actual derivatives of two simultaneously applied pulse knobs and fully evolved source expectations. Propagation, output matching, noise, and finite source duration can reduce accessible rank. Static source transfer is not receiver excitation or useful recovered energy.

References: [Damour and Donoghue](https://arxiv.org/abs/1007.2792) (dilaton/EM mass sensitivities), [Alexandrou et al.](https://arxiv.org/abs/2412.01535) (lattice sigma terms), [Borsanyi et al.](https://arxiv.org/abs/1406.4088) (QCD/QED splitting convention). One-loop heavy-quark decoupling is an illustrative specified matching, with quark-mass directions held fixed.

Einstein-frame gravity health check: F>0 and K_E=M_Pl² K/F + 3 M_Pl² grad(F)grad(F)^T/(2 F²) positive. F is fixed at M_Pl² in the anchor. Scalar-mediated acceleration, clock or mass response, and curvature induced by stress-energy are distinct quantities.
"""
    (root/PORT/'multiscalar_theory.md').write_text(txt)


def plots(root,phase):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/stage6-gauge-mpl')
    os.environ.setdefault('XDG_CACHE_HOME','/tmp/stage6-xdg')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=root/FIG;out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for group in phase['mixed_structures']:
        if not group['structure'].startswith('II_two_scalar'):
            continue
        g=group['rows'];x=[r['distance_m'] for r in g]
        for i,form in enumerate(('o-','s--')):
            axes[0].loglog(x,[r['singular_values'][i] for r in g],form,label=f'{group["structure"]}, {i}')
    axes[0].set(xlabel='Source separation (m)',ylabel='Output gain per unit pulse area',title='Two transmitted singular directions')
    axes[0].legend(fontsize=7)
    src=np.array([r['measured']['actual_source'] for r in phase['nearby_joint_knob_sweep']])
    axes[1].plot(src[:,0],src[:,1],'o',label='Actual joint drive')
    axes[1].set(xlabel='Source S0',ylabel='Source S1',title='Same-input-neighborhood responses')
    axes[1].legend()
    fig.savefig(out/'stage6_portal_rank.png',dpi=145);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--quick',action='store_true')
    p.add_argument('--near-only',action='store_true')
    p.add_argument('--anchor-only',action='store_true')
    p.add_argument('--plots-only',action='store_true')
    a=p.parse_args()
    if a.near_only:
        near_degenerate(a.root,a.quick);return
    if a.plots_only:
        theory_notes(a.root)
        plots(a.root,json.loads((a.root/PORT/'common_operating_point_response.json').read_text()));return
    phase=main_results(a.root,quick=a.quick)
    theory_notes(a.root);plots(a.root,phase)
    if not a.anchor_only:
        near_degenerate(a.root,a.quick)


if __name__=="__main__":
    main()
