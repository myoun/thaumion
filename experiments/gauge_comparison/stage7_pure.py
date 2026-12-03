"""Stage VII pure neutral ABC: exterior interaction audit and scalar instability.

Read prior computed spectra and raw Stage VI rows; no adjustable core is
adopted. All fluid results describe ideal pressure + scalar mean field under
stated dilute/weak assumptions, not the microscopic bulk equation of state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.integrate import DOP853, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import erfcx,gamma,jv,jvp,zeta

from . import stage6_feasibility as s6

ROOT=Path(__file__).resolve().parents[2]
RP=Path('results/gauge_comparison')
OUT=RP/'pure_mana'
FIG=RP/'figures'
C=s6.C
HC=s6.HC
HBAR=s6.HBAR
KB=s6.KB
EV_KG=s6.EV_KG
EV_TO_J=s6.QE
PRESSURE_TO_PA=EV_TO_J/HC**3
ALPHA=s6.ALPHA
WITNESS_GROUP='also_ordinary_below_1pct_Newtonian'
MICRO_KEYS=['m0_eV','alpha0','mphi_eV','W_mana_scale','W_ordinary_scale']
OVERLAP=1.e-3
COMPOSITE_SPIN_G=2


def read(root,name):
    return json.loads((root/RP/name).read_text())


def write(root,name,obj):
    p=root/OUT/name
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,
                              default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a.item())+'\n')
    tmp.replace(p)


def _micro_tuple(row):
    return tuple(tuple(row[k]) if isinstance(row[k],list) else row[k] for k in MICRO_KEYS)


def witnesses(root):
    raw_path=root/RP/'parameter_space/feasibility_scan.json'
    raw=json.loads(raw_path.read_text())
    flags=read(root,'parameter_space/constraint_intersections.json')['counts'][WITNESS_GROUP]['flags']
    kept={}
    for i,r in enumerate(raw['rows']):
        if all(r['classification_flags'][f] for f in flags):
            kept.setdefault(_micro_tuple(r),[]).append((i,r))
    assert len(kept)==5 and sum(map(len,kept.values()))==10
    reps=[]
    by=read(root,'emergent_properties/stage5_state_sources.json')['cases']
    c=next(a for a in by if a['candidate']=='II_rank2_eta_1' and a['seed']==329 and a['mass_by_species']==[1.,1.,1.])
    S=np.array(c['states'][0]['source_vector'])
    g=float(c['energies'][0])
    for j,(_,group) in enumerate(sorted(kept.items()),1):
        assert len(group)==2 and {x['kinetic_cross_c'] for _,x in group}=={0.,.01}
        i,r=next(a for a in group if a[1]['kinetic_cross_c']==0.)
        fields={k:r[k] for k in MICRO_KEYS}
        m,a=fields['m0_eV'],fields['alpha0']
        E=m*a**2; l=HC/(m*a)
        # EXACT Stage VI convention; same selected raw rows, no retuning.
        M=3*m+E*g
        q=E*S*r['W_mana_scale']*s6.W
        reps.append(dict(name=f'Strict_{j}',raw_row_zero_based=[k for k,_ in group],
                         c_variants=[a['kinetic_cross_c'] for _,a in group],
                         **fields,e0_eV=E,ell0_m=l,ABC_mass_eV=M,ABC_mass_kg=M*EV_KG,
                         scalar_charge=q,raw_representative_c0=r))
    return reps,dict(file='parameter_space/feasibility_scan.json',sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                raw_count=raw['count'],strict_flags=flags,strict_count=10,distinct_scalar_points_ignoring_c_tag=5,
                not_certified_joint_physical_domains=True,
                note='At leading c^0 the two c variants for each tuple have the same scalar and pure gas/cluster dynamics.')


def spectrum_details(root):
    spectra=read(root,'emergent_properties/trimer_response.json')['cases']
    t=read(root,'few_body/neutral_trimer.json')['cases']
    out=[]
    for r in spectra:
        m=next(x for x in t if x['candidate']==r['candidate'] and x['masses']==[1.,1.,1.] and x['seed']==329)
        r0=r['basis_ladder'][-1]
        E=np.array(r0['deltas'])
        D=np.array(r0['transition_dipoles'])
        A=2*(D.T/E)@D
        # r_ABC,CM RMS from E[sum |r_i-Rcm|²]/3 = sum_ij E[r_ij²]/9.
        rpd=m['basis_ladder'][-1]['rms_pair_distance']
        rms=float(np.sqrt(np.sum(np.array(list(rpd.values()))**2)/9))
        maxi=float(max(rpd.values()))
        c6=float(r0['C6_same_species'])
        lo_gap=r0['dissociation_threshold']-r0['ground_energy_upper']
        Dshape=float(r0['lowest_dipole_active_gap_Ritz'])
        out.append(dict(candidate=r['candidate'],eta=r['eta'],C6=c6,delta=E,dips=D,
                        alpha0_atomic=A,rms_CM_ell0=rms,max_rms_pair_ell0=maxi,
                        conservative_exterior_inner_R_ell0=max(8.,4*maxi),
                        certified_binding_gap_lower_E0=lo_gap,
                        brightest_low_D_gap_Ritz_E0=Dshape,
                        estimated_retardation_crossover_R_ell0=1/(ALPHA*Dshape),
                        stage2_C6_last_fractional_change=r['last_rung_C6_relative_change']))
    return out


def alpha_imag(e,d,x):
    arr=np.array(x)[...,None]
    q=2*e/(e*e+arr**2)
    return np.einsum('...n,na,nb->...ab',q,d,d,optimize=True)


def cp_effective_c6(e,d,R,a0=ALPHA,n=160):
    """Dipole Casimir-Polder kernel for equal polarizable ABCs, all massless gauge channels."""
    x,w=np.polynomial.legendre.leggauss(n)
    y=(x+1)*.5
    scale=max(1e-3,min(1.,1/(a0*R))) if R>0 else 1.
    xi=scale*y/(1-y)
    wj=.5*w*scale/(1-y)**2
    a=alpha_imag(e,d,xi)
    z=xi*(a0*R)
    poly=3+6*z+5*z**2+2*z**3+z**4
    f=np.einsum('...ij,...ji->...',a,a,optimize=True)*np.exp(-2*z)*poly
    return float(wj@f/np.pi)


def exact_tail(c6,mu,R,theta):
    """u/u'=tan(theta)*R as a label for an unknown elastic inner boundary."""
    z=np.sqrt(2*mu*c6)/(2*R**2)
    vals=[]; slopes=[]
    for nu in (-.25,.25):
        vals.append(np.sqrt(R)*jv(nu,z))
        slopes.append((.5*jv(nu,z)-2*z*jvp(nu,z))/np.sqrt(R))
    a,b=np.linalg.solve([vals,slopes],[np.sin(theta),np.cos(theta)/R])
    # u ~ a*G*R+b*C; ratio C/G=(sqrt(2muC6)/4)^1/2 Gamma(.75)/Gamma(1.25).
    gamma_scale=(np.sqrt(2*mu*c6)/4)**.5*gamma(.75)/gamma(1.25)
    if abs(a)<1e-14*np.linalg.norm([a,b]):
        return None
    return float(-b/a*gamma_scale)


def outward_tail(c6,mu,R,theta,outer=4000.):
    """Independent real-space integration of u''=2muV u."""
    # Coordinate x=r/R; u_x'(1)=cos(theta), stable for all choices.
    hi=outer/R
    phi=2*mu*c6/R**4
    q=solve_ivp(lambda x,u:(u[1],-phi/x**6*u[0]),(1.,hi),
                (np.sin(theta),np.cos(theta)),method='DOP853',rtol=4e-13,atol=4e-13)
    assert q.success
    u,up=q.y[:,-1]
    return float(outer-R*u/up)


def interaction_audit(root,models,strict):
    out=[]
    for q in models:
        R=q['conservative_exterior_inner_R_ell0']
        C6=q['C6'];mu=1.5
        paper=cp_effective_c6(q['delta'],q['dips'],0.)
        assert abs(paper/C6-1)<2.e-5
        b6=(2*mu*C6)**.25
        iscores=[]
        for r0 in (R,1.6*R):
            roots=[]
            for th in (0.,.45,1.0,1.5,1.56,1.59,1.7,2.1,2.7):
                analytic=exact_tail(C6,mu,r0,th)
                if analytic is None:
                    continue
                num=outward_tail(C6,mu,r0,th)
                assert abs(analytic-num)<1e-6*max(abs(analytic),1)
                # Reconstruct Robin parameter alpha=u'(Rm)/u(Rm). It can
                # encode an unknown attraction OR repulsion. No fitted value.
                roots.append(dict(theta=th,scattering_length_ell0=analytic,integration_check_ell0=num))
            # The boundary giving the constant-at-infinity J_+ solution is singular.
            x=np.sqrt(2*mu*C6)/(2*r0**2)
            V=np.sqrt(r0)*jv(.25,x)
            der=(.5*jv(.25,x)-2*x*jvp(.25,x))/np.sqrt(r0)
            theta_pole=float(np.arctan2(V,r0*der)%np.pi)
            dist_close=.0005
            for sign in (-1,1):
                th=theta_pole+sign*dist_close
                roots.append(dict(theta=th,scattering_length_ell0=exact_tail(C6,mu,r0,th),
                                  near_unknown_core_resonance=True))
            iscores.append(dict(matching_R_ell0=r0,theta_at_scattering_length_pole=theta_pole,
                         exterior_Dirichlet_Birman_Schwinger_trace_upper=2*mu*C6/(20*r0**4),
                         conventional_vdw_length_ell0=b6,conditional_scattering_examples=roots))
        vols=[]
        for r in (R,2*R,12*R,80*R,1200*R):
            est=cp_effective_c6(q['delta'],q['dips'],r)
            hi=cp_effective_c6(q['delta'],q['dips'],r,n=224)
            vols.append(dict(R_ell0=r,effective_C6=est,relative_quad_difference=abs(hi-est)/max(hi,1e-30),
                             potential_E0=-est/r**6,
                             ratio_to_nonretarded_abs=est/C6,
                             asymptotic_retarded_C7=23/(4*np.pi*ALPHA)*float(np.trace(q['alpha0_atomic']@q['alpha0_atomic']))))
        out.append({k:v for k,v in q.items() if k not in ('delta','dips')}|dict(
            C6_independent_imaginary_frequency_integral=paper,
            dipole_dispersion_at_large_R=vols,core_sensitivity=iscores,
            exterior_band_dispersion_negative_C6_does_not_fix_short_range=True))
    write(root,'cluster_interactions.json',dict(scope='Only massless-gauge electric dipole dispersion at R at least matching radius. Core exchange, Pauli constraints, overlap, collective screening, rearrangement, absorption and genuine many-body forces unresolved; not a global effective potential.',
        Rmin_rule='Max(8 ell0, 4 times largest prior RMS constituent pair distance). This is a conservative audit convention, not a proof all higher multipoles are negligible.',
        C6='Same-gauge and cross-gauge fluctuation response is tr[alpha(i xi)^2] in the equal-cluster Casimir-Polder formula.',
        scattering='As an inverse problem, the unknown elastic core is represented by all Robin log derivatives on the exterior. A Dirichlet exterior is only a diagnostic showing the tail alone need not bind; no repulsion added to the Hamiltonian.',
        nonretarded_robin_approximation_note='Zero-energy diagnostics solve the R^-6 tail with nonretarded continuation. Retardation weakens the far tail; near a scattering-length pole this cannot be treated as controlled accuracy.',
        true_total_scattering_length_and_effective_range_known=False,cases=out,
        independently_sourced_previous_paths=['emergent_properties/trimer_response.json','few_body/neutral_trimer.json',
                            'chemistry/trimer_interactions.json','chemistry/pinned_relaxation.json','many_body/fermionic_aggregation.json']))
    return out


def Aphi(k,q,m,gamma2=0.):
    return float(np.sum(np.asarray(q)**2/(k*k+np.asarray(m)**2+gamma2)))


def pressure_slope(n,M,kind,T=0.,g=2):
    if kind=='classical':
        return KB*T
    if kind=='adiabatic_classical':
        return (5/3)*KB*T
    if kind=='ideal_degenerate_fermion':
        return (6*np.pi**2*n/g)**(2/3)/(3*M)
    if kind=='ideal_BEC':
        return 0.
    raise ValueError(kind)


def fluid_growth(k,n,M,q,m,pressure,quantum):
    """Full coupled scalar/fluid linear instability. k,omega measured in eV."""
    if k<=0:
        return 0.,0.,0.
    h=k*k/M
    qp=k*k/4/M if quantum else 0.
    cold=n*Aphi(k,q,m)
    static=h*(cold-pressure-qp)
    if static<=0:
        return 0.,0.,0.
    # theta is gamma^2 / gamma^2_static. Dividing by h retains precision
    # where scalar frequencies and collective growth differ by many orders.
    fun=lambda x:(x*static/h+pressure+qp)-n*Aphi(k,q,m,x*static)
    if fun(1.)<=0.:
        ans=1.
    else:
        ans=brentq(fun,0.,1.,xtol=2e-14)
    gamma2=ans*static
    gap=abs(fun(ans))/max(cold,1e-300)
    return float(np.sqrt(gamma2)),float(np.sqrt(static)),float(gap)


def collisionless_growth(k,n,M,q,m,T):
    """Imaginary-frequency Vlasov pole of a Maxwellian (no collision rates)."""
    temp=KB*T
    cold=n*Aphi(k,q,m)
    if k<=0 or cold<=temp:
        return 0.
    vT=np.sqrt(2*temp/M)
    upper=np.sqrt((k*k/M)*cold)
    def W(y):
        if y>28:
            s=1/(2*y*y)
            return s-3*s*s+15*s**3-105*s**4
        return 1.-np.sqrt(np.pi)*y*erfcx(y)
    def f(x):
        g=x*upper
        return n*Aphi(k,q,m,g*g)/temp * W(g/(k*vT))-1
    return float(upper*brentq(f,0.,1.,xtol=1e-13))


def _possible_shell(S):
    # Legendre: a nonnegative integer is a sum of three squares iff it is not
    # of the form 4^a (8b+7). Direction multiplicities are not needed.
    if S<=0:
        return False
    while S%4==0:
        S//=4
    return S%8!=7


def discrete_box(n,M,q,m,pressure,quantum,box_m,k_hd,Tmaxwell=None):
    kf=2*np.pi*HC/box_m
    def bracket(k):
        return n*Aphi(k,q,m)-pressure-(k*k/(4*M) if quantum else 0.)
    low=bracket(kf)
    if kf>k_hd:
        return dict(box_m=box_m,lowest_mode_k_eV=kf,valid_hydrodynamic_modes=False,
                    fluid_unstable_mode_found=False,reason='Lowest mode lies outside declared coarse-graining range.')
    if low<=0:
        return dict(box_m=box_m,lowest_mode_k_eV=kf,valid_hydrodynamic_modes=True,
                    fluid_unstable_mode_found=False,reason='Monotone static instability condition already nonpositive at first allowed shell.',
                    lowest_mode_binding_minus_pressure_eV=low,
                    collisionless_lowest_growth_per_s=collisionless_growth(kf,n,M,q,m,Tmaxwell)/HBAR if Tmaxwell else None)
    high=k_hd
    truncated=bracket(high)>0
    if not truncated:
        high=np.exp(brentq(lambda s:bracket(np.exp(s)),np.log(kf),np.log(high),xtol=2e-12))
    growth=lambda t:fluid_growth(t,n,M,q,m,pressure,quantum)[0]
    opt=minimize_scalar(lambda x:-growth(np.exp(x)),
                        bounds=(np.log(kf),np.log(high)),method='bounded',options={'xatol':2e-8})
    kbest=np.exp(opt.x);gp_cont=-opt.fun
    nearest=round((kbest/kf)**2)
    allowed=[h for h in set([1,*range(max(1,nearest-16),nearest+17)]) if _possible_shell(h) and kf*np.sqrt(h)<=high]
    shell=max(allowed,key=lambda s:growth(kf*np.sqrt(s)))
    kd=kf*np.sqrt(shell)
    gv,instant,err=fluid_growth(kd,n,M,q,m,pressure,quantum)
    assert err<1e-10
    return dict(box_m=box_m,lowest_mode_k_eV=kf,valid_hydrodynamic_modes=True,
                fluid_unstable_mode_found=True,lowest_mode_binding_minus_pressure_eV=low,
                cutoff_k_eV=high,cutoff_set_by_coarse_graining=truncated,
                continuous_best_k_eV=kbest,continuous_best_growth_per_s=gp_cont/HBAR,
                near_optimal_allowed_shell_j_squared=shell,allowed_mode_k_eV=kd,
                mode_wavelength_m=2*np.pi*HC/kd,
                allowed_mode_growth_per_s=gv/HBAR,e_fold_time_s=HBAR/gv,
                analogous_instantaneous_growth_per_s=instant/HBAR,
                retarded_linear_EOM_relative_residual=err,
                collisionless_lowest_growth_per_s=collisionless_growth(kf,n,M,q,m,Tmaxwell)/HBAR if Tmaxwell else None)


def mean_field_p(n,M,A0,kind,T=0.,g=2):
    if kind=='classical':
        Pk=n*KB*T; der_k=KB*T
    elif kind=='ideal_degenerate_fermion':
        Pk=n*(6*np.pi**2*n/g)**(2/3)/(5*M);der_k=(5/3)*Pk/n
    elif kind=='ideal_BEC':
        Pk=der_k=0.
    else:
        raise ValueError(kind)
    Pa=-.5*n*n*A0
    return dict(kinetic_pressure_Pa=Pk*PRESSURE_TO_PA,scalar_pressure_Pa=Pa*PRESSURE_TO_PA,
                total_partial_pressure_Pa=(Pk+Pa)*PRESSURE_TO_PA,
                bulk_modulus_Pa=n*(der_k-n*A0)*PRESSURE_TO_PA)


def quantum_thermal_scales(n,M,g=2):
    return dict(ideal_BEC_Tc_K=(2*np.pi/M)*(n/zeta(1.5))**(2/3)/KB,
                ideal_spin_half_TF_K=(6*np.pi**2*n/g)**(2/3)/(2*M*KB),
                lowest_MB_T_for_D_le_0p1_K=(2*np.pi/M)*(10*n/g)**(2/3)/KB)


def estimate_dispersion_k0(q,row):
    R=q['conservative_exterior_inner_R_ell0']
    x=np.geomspace(R,200*R,31)
    c6=q['C6']; a=row['alpha0']
    e,d=q['delta'],q['dips']
    vals=np.array([cp_effective_c6(e,d,r,a0=a,n=112) for r in x])
    logdir=np.log(x)
    from scipy.integrate import simpson
    integral=4*np.pi*simpson(vals/x**3,x=logdir)
    bound=4*np.pi*c6/(3*R**3)
    tail_bound=4*np.pi*c6/(3*x[-1]**3)
    assert integral<bound*1.00002
    scaler=row['e0_eV']*(row['ell0_m']/HC)**3
    return dict(dipole_tail_k0_integral_magnitude_eV_neg2=integral*scaler,
                nonretarded_upper_k0_eV_neg2=bound*scaler,
                omitted_tail_upper_eV_neg2=tail_bound*scaler,
                scope='Nonretarded envelope and sampled retarded continuum on R≥Rmatch only; not a measured scattering/contact coefficient.')


def _plus_anchor(root,strict):
    r=read(root,'parameter_space/constraint_intersections.json')['common_anchor']
    S=np.array(r['mana_ground_and_two_bright_charges'][0])
    # Archived ground charge and mass have exact Stage VI values.
    fields={k:r[k] for k in MICRO_KEYS}
    M=r['mana_rest_mass_eV']
    return strict+[dict(name='Common_StageVI_anchor_not_strict',c_variants=[r['kinetic_cross_c']],
                        **fields,e0_eV=r['e0_eV'],ell0_m=r['a0_m'],
                        ABC_mass_eV=M,ABC_mass_kg=M*EV_KG,scalar_charge=S,
                        raw_representative_c0=None)]


def scalar_and_eos(root,models,rows,wit):
    qref=next(q for q in models if q['candidate']=='II_rank2_eta_1')
    R=qref['conservative_exterior_inner_R_ell0']
    fluid=[];conditions=[];zero=[]
    for r in rows:
        M=r['ABC_mass_eV'];m=np.asarray(r['mphi_eV']);q=np.asarray(r['scalar_charge'])
        l=r['ell0_m'];Wphi=r['W_mana_scale']*s6.W
        A=Aphi(0.,q,m)
        n_d_m=OVERLAP/(R*l)**3
        n_d=n_d_m*HC**3
        n_1kg_m=1000./r['ABC_mass_kg']
        n_1kg=n_1kg_m*HC**3
        trace=M*np.sum(q*q/(4*np.pi*m))
        # Same pair-only condition a_witness < 1 is sufficient to exclude
        # any bound state for scalar-only pure Yukawa with point clusters.
        qself=float(np.max(abs(Wphi*n_d*q/m**2)))
        # Honest tail-only estimate: short-range part & U(1) sector not attached to EOS.
        integ=estimate_dispersion_k0(qref,r)
        decomp={**integ,'scalar_k0_eV_neg2':A,
                'retarded_dipole_exterior_to_scalar_k0_ratio':integ['dipole_tail_k0_integral_magnitude_eV_neg2']/A}
        Tc=quantum_thermal_scales(n_d,M,COMPOSITE_SPIN_G)
        TJ=n_d*A/KB
        f_t=pressure_slope(n_d,M,'ideal_degenerate_fermion',g=COMPOSITE_SPIN_G)
        vol=n_d_m*(HC/m[0])**3
        f_density=n_d*(f_t/(n_d*A))**3
        safe=Tc['lowest_MB_T_for_D_le_0p1_K']
        k_hd=.1*HC*n_d_m**(1/3)
        # Minimum shell count and scalar-fluid mode scan for two actual
        # number-density assumptions; the low one is much sparser.
        byden=[]
        for factor in (1.,1e-6):
            nn=n_d*factor; nm=nn/HC**3
            cut=.1*HC*nm**(1/3)
            sqs=quantum_thermal_scales(nn,M,COMPOSITE_SPIN_G)
            bymode=[]
            for kind,Tk in [('classical',max(300.,sqs['lowest_MB_T_for_D_le_0p1_K'])),
                            ('adiabatic_classical',max(300.,sqs['lowest_MB_T_for_D_le_0p1_K'])),
                            ('ideal_degenerate_fermion',0.),('ideal_BEC',0.)]:
                dx=pressure_slope(nn,M,kind,Tk,COMPOSITE_SPIN_G)
                cases=[discrete_box(nn,M,q,m,dx,kind=='ideal_BEC',L,cut,
                                    Tmaxwell=Tk if kind=='classical' else None)
                       for L in (.0001,.001,.1,1.,100.)]
                bymode.append(dict(mode=kind,temperature_K=Tk,pressure_slope_eV=dx,
                                   analytic_long_wave_margin_eV=nn*A-dx,boxes=cases))
            # Classical Jeans extrapolation far below statistical validity,
            # used only as a numerical shape check of pressure and Vlasov.
            Tk=nn*A/(4*KB)
            extra=[discrete_box(nn,M,q,m,KB*Tk,False,L,cut,Tmaxwell=Tk) for L in (.0001,.1)]
            byden.append(dict(density_relative_dilute_ceiling=factor,n_m_neg3=nm,
                        classical_inapplicable_cold_limit_probe=dict(T_K=Tk,
                            degeneracy_parameter_per_spin=nm*(2*np.pi/(M*KB*Tk))**1.5*HC**3/2,
                            boxes=extra),modes=bymode))
        # Temperature/density ceiling for comparison to hypothetical 1 kg/1000 kg m^-3.
        support=quantum_thermal_scales(n_1kg,M,COMPOSITE_SPIN_G)
        test_m_H,test_log_H=s6.ordinary_slopes()
        qtest=test_m_H*test_log_H*r['W_ordinary_scale']
        standoff=.01
        # Every point in the source half space has positive projection on the
        # plane normal. Thus its integral at maximum density upper-bounds any
        # bounded source entirely in that half space, for positive q_i q_Hi.
        assert np.all(q*qtest>=0)
        halfspace_acc=C*C/HC*n_d/(2*test_m_H)*float(np.sum(q*qtest*np.exp(-standoff*m/HC)/m))
        raw=r['raw_representative_c0']
        geom_scale=n_d/n_1kg
        local_det=dict(test_mass_kg=.001,test_composition_stage6_H_like=True,standoff_m=standoff,
                       halfspace_at_max_audited_dilute_density_upper_acc_m_s2=halfspace_acc,
                       halfspace_upper_force_N=.001*halfspace_acc,
                       required_acceleration_stage6_m_s2=.001,
                       relative_to_required_stage6_detection=halfspace_acc/.001,
                       fixed_original_sphere_mass_at_dilute_ceiling_kg=geom_scale,
                       fixed_original_sphere_acceleration_at_dilute_ceiling_m_s2=(geom_scale*raw['pure_mana_fixed_density_acc_m_s2'] if raw else None),
                       assumptions='Same Stage VI H-like point test scalar charges, uniform max density of one prepared trimer species beneath a plane, linear unscreened scalar equation. Not a universal force bound on dense unknown phases or on other standoffs/geometries.')
        ncl0=2*KB*300/A
        zero.append(dict(name=r['name'],fixed_model='Ideal pressure plus scalar Hartree only',
                     ideal_classical_T300_nonzero_P0_n_m_neg3=ncl0/HC**3,
                     classical_at_P0=mean_field_p(ncl0,M,A,'classical',300),
                     classical_nonzero_P0_within_dilute=ncl0<=n_d,
                     classical_isothermal_bulk_modulus_sign_at_P0='negative',
                     classical_adiabatic_bulk_modulus_sign_at_same_P0='negative (gamma=5/3<2)',
                     ideal_fermion_nonzero_P0_n_m_neg3=(6/5)**3*f_density/HC**3,
                     fermi_at_P0=mean_field_p((6/5)**3*f_density,M,A,'ideal_degenerate_fermion'),
                     ideal_fermion_nonzero_P0_within_dilute=(6/5)**3*f_density<=n_d,
                     degeneracy_bulk_modulus_sign_at_P0='negative',
                     ideal_BEC_has_no_finite_density_P0=True,
                     pressure_at_max_tail_dilute=dict(classical_300=mean_field_p(n_d,M,A,'classical',300),
                        fermion_T0=mean_field_p(n_d,M,A,'ideal_degenerate_fermion'),
                        ideal_condensate_T0=mean_field_p(n_d,M,A,'ideal_BEC')),
                     physical_eos_unverified=True))
        conditions.append(dict(name=r['name'],source_knobs={key:r[key] for key in MICRO_KEYS},ground_trimer_kg=r['ABC_mass_kg'],
                     matching_radius_m=R*l,maximum_tail_dilute_n_m_neg3=n_d_m,
                     tail_dilute_mass_density_ceiling_kg_m3=n_d_m*r['ABC_mass_kg'],
                     density_1000_cloud_counterfactual=dict(n_m_neg3=n_1kg_m,
                        spacing_over_ell0=n_1kg_m**(-1/3)/l,n_Rmatch_cubed=n_1kg_m*(R*l)**3,
                        stats_T_scales_if_field_assumptions_continued=support,
                        dilute_tail_model_valid=n_1kg<=n_d),
                     scales_at_dilute_ceiling=Tc,Jeans_T_infinite_classical_ceiling_K=TJ,
                     scalar_Jeans_T_to_MB_criterion_T_at_max_dilute=TJ/safe,
                     scalar_attraction_to_ideal_T0_Fermi_derivative_at_ceiling=n_d*A/f_t,
                     scalar_plus_exterior_dispersion_bound_to_MB_derivative=n_d*(A+integ['nonretarded_upper_k0_eV_neg2'])/(KB*safe),
                     scalar_plus_exterior_dispersion_bound_to_T0_Fermi_derivative=n_d*(A+integ['nonretarded_upper_k0_eV_neg2'])/f_t,
                     exterior_dispersion_fluid_caveat='Upper magnitude bound on a tail-only Hartree integral. It does not upper-bound full microscopic scattering or contact/overlap terms.',
                     scalar_only_Fermi_uniform_spinodal_density_m_neg3=f_density/HC**3,
                     statement_lower_density_ratio='Weakening density reduces ratio nA/T_MB and nA/(dP_F/dn) as n^(1/3); finite k further suppresses attraction.',
                     dilute_source_visibility_screen=local_det,
                     ideal_BEC_possible_only_if_cold_and_equilibrated=True,
                     BEC_not_self_bound=True))
        fluid.append(dict(name=r['name'],source_parameters={k:r[k] for k in MICRO_KEYS},
                     dark_species_density_assumption='Prepared neutral ABC composites; no formation or thermalization law assumed.',
                     ABC_charge=r['scalar_charge'],ABC_mass_eV=M,C6_matching_scope=decomp,
                     point_scalar_only_Bargmann_trace=float(trace),point_scalar_only_no_two_body_bound_certified=bool(trace<1),
                     dilute_ceiling_n_m_neg3=n_d_m,longest_range_neighbors_order_volume=float(vol),
                     uniform_scalar_field_Wilson_argument_dilute_ceiling=qself,
                     scattering_length_sufficient_to_cancel_scalar_attraction_long_wave_m=M*A/(4*np.pi)*HC,
                     that_length_over_ell0=M*A/(4*np.pi)*HC/l,
                     density_modes=byden))
        print(r['name'], 'overlap_n',n_1kg_m*(R*l)**3,'TJ/MB',TJ/safe,'scalar point trace',trace,
              file=__import__('sys').stderr,flush=True)
    write(root,'condensation_conditions.json',dict(
        tracked_stage6_witness_inputs=wit,
        externally_applied_pressure_vs_self_bound='BEC refers to occupation of quantum states, not p=0 self-bound material. No bulk EOS, vapor pressure, liquid-solid boundary or critical temperature of interactions established.',
        proposed_valid_dilute_ceiling='n*Rmatch^3<=10^-3; criterion imposed only for exterior trimer description, not a universal definition.',
        composite_statistics='In three dimensions a stable composite of odd number of ordinary fermionic constituents is fermionic; even number is bosonic, absent extra topological charges. This is independent of armchair treatment of internal exchange or saturating Pauli pressure of overlapping trimers.',
        cases=conditions))
    write(root,'scalar_aggregation.json',dict(
        eom='Linearized scalar+fluid: omega²=(k²/M)*(dPkin/dn+k²/(4M) for BEC)−(n/M)*k² sum q²/(k²+m²−omega²). Physical growth evaluated at omega=i gamma. For ideal BEC quantum pressure term is retained; no short-distance contact coefficient specified.',
        finite_box='Periodic cubic perturbations, uniform k=0 mode removed (N fixed). k=2pi |j|/L, j integer. Test physically resolved k≤0.1/mean-spacing, then near-continuous-max allowed shells; not literal isolated boundary conditions.',
        fluid_vlasov_caveat='Collision probabilities not established. Classical longwave candidates calculated with isothermal or adiabatic closure, supplemented by collisionless Maxwellian pole on stated diagnostic rows. The deliberately cold classical extrapolation is quantum-degenerate and explicitly invalid.',
        scalar_sign='Identical-state q_i q_i positive, giving attraction; fields linear, canonical massive scalars. Bose instability alone omits known exterior dispersive attraction and all unknown contact, overlap, losses and exchanges.',
        classification='Conditional linear density growth not stable matter or route to newly verified equilibrium. No formation or cooling assumed.',
        cases=fluid))
    write(root,'stability_analysis.json',dict(
        ideal_pressure_plus_scalar_Hartree='P=Pkin−(A(0)/2)*n². P=0 at finite n is not enough. Classical or ideal Fermi pressure has effective power <2, so all finite zero-pressure roots of this approximation have K<0. Ideal uniform condensate Pkin=0, attraction remains.',
        scalar_two_body_bound_note='Pure point-Yukawa exterior model can be certified not to dimer-bind when 2mu∫r|V|dr<1. Combined physical core and dispersive interaction not bounded by this criterion.',
        prior_fermion_bounds='Prior Coulomb fermionic stability does not cover added scalar charges. No scalar-interacting bulk bound or EOS proven.',
        interpretation='Dense 1000 kg/m³ trial geometry in Stage VI is not a realized phase. Cold mean-field instability may just concentrate until invalid core densities; it does not imply bounded finite-density equilibrium.',
        zero_pressure_analysis=zero))
    return conditions,fluid,zero

def plot(root,inter,conditions,fluid):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/stage7-pure-mpl')
    os.environ.setdefault('XDG_CACHE_HOME','/tmp/stage7-pure-xdg')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f,ax=plt.subplots(1,3,figsize=(14.3,4.1),layout='constrained')
    for row in inter:
        se=row['dipole_dispersion_at_large_R']
        ax[0].loglog([r['R_ell0'] for r in se],[r['ratio_to_nonretarded_abs'] for r in se],'o-',label=row['candidate'].replace('_rank2_eta_',' ').replace('_rank1_matched',''))
    ax[0].set(xlabel='Separation / ell0',ylabel='Retarded / nonretarded dipole potential',title='No core extrapolation')
    ax[0].legend(fontsize=7)
    cond=conditions[:5]
    labels=[x['name'].replace('Strict_','W') for x in cond]
    X=np.arange(len(cond))
    ax[1].semilogy(X,[r['Jeans_T_infinite_classical_ceiling_K'] for r in cond],'o-',label='Scalar Jeans threshold')
    ax[1].semilogy(X,[r['scales_at_dilute_ceiling']['lowest_MB_T_for_D_le_0p1_K'] for r in cond],'s--',label='Classical dilute lower T')
    ax[1].semilogy(X,[r['scales_at_dilute_ceiling']['ideal_BEC_Tc_K'] for r in cond],'^--',label='Ideal BEC T')
    ax[1].set_xticks(X,labels)
    ax[1].set(ylabel='Temperature (K)',title='Maximum audited dilute density')
    ax[1].legend(fontsize=7)
    for r in fluid[:5]:
        boxes=r['density_modes'][0]['modes'][-1]['boxes']
        g=[z for z in boxes if z['fluid_unstable_mode_found']]
        if g:
            ax[2].loglog([x['box_m'] for x in g],[x['e_fold_time_s'] for x in g],'o-',label=r['name'].replace('Strict_','W'))
    ax[2].set(xlabel='Periodic box side (m)',ylabel='e-fold time (s)',title='Ideal BEC + scalar only; not EOS')
    ax[2].legend(fontsize=7)
    dest=root/FIG;dest.mkdir(exist_ok=True,parents=True)
    f.savefig(dest/'stage7_pure_condensation.png',dpi=135);plt.close(f)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    a=p.parse_args()
    strict,meta=witnesses(a.root)
    mod=spectrum_details(a.root)
    inter=interaction_audit(a.root,mod,strict)
    cond,fluid,_=scalar_and_eos(a.root,mod,_plus_anchor(a.root,strict),meta)
    plot(a.root,inter,cond,fluid)


if __name__=='__main__':
    main()
