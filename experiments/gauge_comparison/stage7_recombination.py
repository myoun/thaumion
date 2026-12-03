"""Stage VII A1/A2: exact binary Coulomb E1 coefficients and conditional ABC chemistry."""
from __future__ import annotations

import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import least_squares
from scipy.special import logsumexp, roots_legendre

from .stage5_capture import hydrogenic_stobbe_scaled
from .stage5_mixed import calibrated_portal
from .stage3_response import gauge_terms
from .stage6_dynamics import emit

ROOT=Path("results/gauge_comparison")
DEFAULT=ROOT/"natural_formation"
HBARC=1.9732698044404107e-7  # eV m
HBAR=6.582119569e-16
CLIGHT=299792458.
ME=510998.95
ALPHA=1/137.035999177
KB=8.617333262e-5
YEAR=31557600.
LABELS=(('I_rank1_matched',1.),('II_rank2_eta_0.5',.5),('II_rank2_eta_1',1.))
TEMPS=(.01,.1,1.,10.,100.,1000.)
DENS=(1.,1e6,1e12,1e18)


def panels(ta):
    points=[0.,.1,.5,1.,2.,5.,12.,25.,50.,100.]
    points.extend(x/ta for x in (.03,.3,1.,3.,10.,30.,100.) if 1e-13<x/ta<100.)
    return np.unique(points)


def stimulated_inverse_norm(s,tau,stimulated):
    return 1./(-np.expm1(-1/tau-s)) if stimulated else np.ones_like(s)


def _integrands(s,tau,stimulated):
    x=np.sqrt(np.maximum(1e-300,tau*s))
    return np.exp(-s)*(1+tau*s)**2*hydrogenic_stobbe_scaled(x)*stimulated_inverse_norm(s,tau,stimulated)


def integrated(tau,stimulated=False,rule='quad'):
    cuts=panels(tau)
    if rule=='quad':
        return float(sum(quad(lambda s:_integrands(s,tau,stimulated),a,b,epsabs=2e-12,epsrel=2e-10)[0]
                         for a,b in zip(cuts[:-1],cuts[1:])))
    if rule=='gauss':
        x,w=roots_legendre(64)
        a,b=cuts[:-1,None],cuts[1:,None]
        ni=(a+b)/2+(b-a)*x/2
        return float(np.sum((b-a)*w*_integrands(ni,tau,stimulated)/2))
    raise ValueError(rule)


def _logsaha(mu,B,T):
    return 1.5*np.log(2*np.pi/(mu*T))+3*np.log(HBARC)+B/T


def _rate_from_log(z):
    return float(np.exp(z)) if z>-740 else 0.


def pair_rate(mu,alpha_bind,alpha_rad,T):
    """Thermal rate into the 1s ground dimer only, Si m³/s; energies in eV.

    The dimensionless Milne/Stobbe cross section multiplies a² αrad αbind²,
    with a=ℏc/(µ αbind). αrad includes the sum over massless vector directions.
    For unit spin degeneracy, photon helicity degeneracy gives Milne factor 2.
    """
    B=.5*mu*alpha_bind**2
    a=HBARC/(mu*alpha_bind); tau=T/B
    cuts=panels(tau)
    Is=integrated(tau,False); Ist=integrated(tau,True)
    pref=CLIGHT*a*a*alpha_rad*alpha_bind**3/np.sqrt(np.pi*tau)
    Ks=pref*Is; Kst=pref*Ist
    # Independent photoionization integral in x=(omega−B)/T.
    # Evaluate the high-frequency factor e^(−B/T) in log domain.
    def integrand(x):
        photon=1+tau*x
        return photon**2*hydrogenic_stobbe_scaled(np.sqrt(tau*x))*np.exp(-x)/(-np.expm1(-B/T-x))
    direct_int=sum(quad(integrand,x,y,epsabs=2e-12,epsrel=2e-10)[0]
                   for x,y in zip(cuts[:-1],cuts[1:]))
    lp=np.log(CLIGHT*a*a*alpha_rad*T*B*B*direct_int/(np.pi**2*np.power(HBARC,3)))-B/T
    ls=_logsaha(mu,B,T)
    lm=np.log(Kst)-ls
    qerr=max(abs(Is/integrated(tau,False,'gauss')-1.),abs(Ist/integrated(tau,True,'gauss')-1.))
    balance=abs(np.expm1(lp-lm))
    assert qerr<5e-7 and balance<5e-10,(B,T,qerr,balance)
    return dict(T_eV=float(T),T_kelvin=float(T/KB),T_over_binding=tau,
                k_spontaneous_m3_s=float(Ks),k_blackbody_stimulated_m3_s=float(Kst),
                blackbody_photoionization_s_inverse=_rate_from_log(lp),log_blackbody_photoionization_s_inverse=float(lp),
                log_Saha_m3=float(ls),log_photoionization_from_Milne_Saha=float(lm),
                relative_error_quadratures=float(qerr),relative_error_independent_detailed_balance=float(balance))


def _elastic_unitarity(mu,T,ell=1):
    """σ_l,inelas≤π(2l+1)/k², Coulomb-distorted flux normalization, thermal MB."""
    return float(np.pi*(2*ell+1)*(HBARC/mu)**2*CLIGHT*np.sqrt(2*mu/(np.pi*T)))


def stage6_common():
    p=ROOT/'parameter_space/common_units.json'
    if p.is_file():
        x=json.loads(p.read_text())['anchors']
        return float(x['m0_eV']),float(x['alpha0'])
    return ME,ALPHA


def interval_ground(label,matched):
    """Stage-II fragment interval; matched Stage VI shift from one bounded perturbation.

    H(c)-H(0) = c² α sum q_axis,i q_axis,j/r_ij, attractive terms supported by
    exact relative kinetic pair bounds. For lower bound use parameter splitting.
    We also use the directly recomputed Stage VI Ritz upper on matched Gram.
    """
    op=ROOT/'few_body/fragmentation_thresholds.json'
    a=json.loads(op.read_text())
    rows=[x for x in a['cases'] if x['candidate']==label and x['masses_by_species']==[1.,1.,1.]]
    frag=next(f for f in rows[0]['fragments'] if f['label']=='ABC')
    if not matched:
        return float(frag['energy_lower']),float(frag['energy_upper']),op.name
    # c=.01 adds c²*q0_i*q0_j. Contributions AB and AC are −2c²/r;
    # BC positive omitted for lower bound. Scale kinetic by 1−e, then use
    # Coulomb dilation on original Hamiltonian and allocate ε*T to the two
    # perturbing pairs by pair form T >= T_pair for any chosen pair.
    # Hence ε*T >= (ε/2)(T_AB+T_AC). Each exact pair ground threshold
    # is −(1/2)*(2c²)²/(2·ε/2)=−2c⁴/ε in E0 units.
    c=.01; error=c*c
    LE=float(frag['energy_lower'])/(1-error)-4*c**4/error
    p=ROOT/'control/radiative_channels.json'
    matched_source=json.loads(p.read_text())['basis_ladder'][-1]
    me,alpha=stage6_common()
    UE=matched_source['ground_energy_eV']/(me*alpha*alpha)
    return LE,UE,op.name+' Coulomb dilation/pair perturbation lower; Stage VI radiative_channels.json Ritz upper'


def model(label,eta,matched=False):
    me,alpha=stage6_common() if matched else (ME,ALPHA)
    masses=np.repeat(me,3)
    ordinary=None
    if matched:
        exact,props=calibrated_portal(1,Fraction(1,100))
        K=np.asarray(props['K'])
        W=np.linalg.inv(K)
        currents=np.asarray(props['bare_current_matrix_dimensionless'])
        J=currents[2:]
        ordinary=currents[0]
        G=np.asarray(exact,dtype=float)[2:,2:]
        assert np.allclose(G,J@W@J.T,rtol=1e-11,atol=1e-12)
    else:
        J,G=gauge_terms(label,eta)
        W=np.eye(len(J[0]))
    assert np.max(abs(J.sum(axis=0)))<1e-11
    code=('stage6_matched_II_eta1_c0p01' if matched else label+'_canonical_c0')
    ground_lo,ground_up,source=interval_ground(label,matched)
    assert ground_lo<ground_up<0
    return dict(code=code,candidate=label,eta=eta,match_stage6=matched,
                me=me,alpha=alpha,masses=masses,charges=J,W=W,G=G,ordinary=ordinary,
                lo=ground_lo,upper=ground_up,source=source)


def reaction_channels(m):
    m_e=m['me']; alpha=m['alpha']; G=m['G']; J=m['charges']; W=m['W']
    chars='ABC'
    E0=m_e*alpha**2
    a=[]
    for i,j in itertools.combinations(range(3),2):
        name=chars[i]+chars[j]; k=3-i-j
        gg=-G[i,j]
        if gg<=0:
            a.append(dict(pair=name,coeff_G=float(G[i,j]),supported_Coulomb_dimer=False,
                          reason='non-attractive point Coulomb channel; no separate attraction added'))
            continue
        mi,mj,ms=(m['masses'][b] for b in (i,j,k))
        mui=float(mi*mj/(mi+mj))
        d=(mj*J[i]-mi*J[j])/(mi+mj)
        dnorm=float(d@W@d)
        alpha_rad=alpha*dnorm; alpha_bind=alpha*gg
        B=.5*mui*alpha_bind**2
        # Rest masses for the Saha kinetics use leading NR constituent masses;
        # binding correction to µ is O(alpha²), irrelevant to this experiment.
        Mij=float(mi+mj); mu2=float(Mij*ms/(Mij+ms))
        Qij=J[i]+J[j]
        assert np.max(abs(Qij+J[k]))<1e-11
        outer_g=float(J[k]@W@J[k])
        d2=(ms*Qij-Mij*J[k])/(Mij+ms)
        p2=float(d2@W@d2)
        distance_ratio=mu2*outer_g/(mui*gg)
        lo2=-B-m['upper']*E0
        hi2=-B-m['lo']*E0
        assert hi2>=lo2>0
        ordinary=m['ordinary']
        vfrac=0. if ordinary is None else min(1.,float((d@W@ordinary)**2/((ordinary@W@ordinary)*dnorm)))
        conditional=[]
        for T in TEMPS:
            U=_elastic_unitarity(mu2,T)
            stimulated_bound=U/(-np.expm1(-lo2/T))
            inverse_bound=_rate_from_log(np.log(stimulated_bound)-_logsaha(mu2,lo2,T))
            conditional.append(dict(T_eV=T,lower=0.,upper=U,
                                    blackbody_stimulated_upper=stimulated_bound,
                                    reverse_photoionization_upper_s_inverse=inverse_bound))
        a.append(dict(pair=name,labels=[i,j,k],coeff_G=float(G[i,j]),supported_Coulomb_dimer=True,
                      B_exact_NR_1s_eV=float(B),alpha_bind=float(alpha_bind),
                      relative_reduced_mass_eV=mui,alpha_E1_radiation=float(alpha_rad),
                      projected_relative_dipole_contraction=dnorm,
                      E1_ordinary_current_projection_fraction=vfrac,
                      dimer_radius_parameter_m=HBARC/(mui*alpha_bind),charge_raw_vector=Qij.tolist(),
                      ABC_second_step=dict(entrance=[name,chars[k]],exit=['ABC','massless_vector'],
                         dimer_plus_spectator_total_gauge_charge=(Qij+J[k]).tolist(),
                         Q_release_interval_eV_at_zero_collision=[float(lo2),float(hi2)],
                         scalar_phase_space_condition='At a given collision energy, the emitted rest mass must be below actual Q+E_kin. A strict massless opening follows from positive lower Q, not the transition amplitude.',
                         L_incoming=1,restriction='Leading E1 from ground dimer s internal and relative p, into spinless S=0 orbital ABC ground only.',
                         relative_dipole_squared_long_range=p2,
                         outer_Coulomb_attraction_over_alpha_EM=outer_g,relative_reduced_mass_eV=mu2,
                         internal_dimer_Bohr_over_outer_relative_Bohr=distance_ratio,
                         controlled_ABC_rate=False,
                         status='Open massless kinematics; no certified continuum overlap or point-composite ground-capture approximation. Three-body rearrangement and competing fragment channels not constructed.',
                         thermal_E1_reaction_unitarity_upper_m3_s=conditional,
                         inverse_constraint='Reverse is conditional detailed balance for the same ground channel. Upper rate uses k_sp≤unitarity, 1+nγ≤1/(1−exp(−Qlo/T)), and Q≥Qlo. No realizable saturation inferred.')))
    return a


def composition_matrix(channels):
    pairs=[x for x in channels if x['supported_Coulomb_dimer']]
    M=[np.eye(3,dtype=int)[i,:].tolist() for i in range(3)]
    for a in pairs:
        i,j,_=a['labels']
        f=np.zeros(3,dtype=int);f[i]=f[j]=1; M.append(f.tolist())
    M.append([1,1,1])
    return np.array(M).T


def reactions(m,channels):
    comp=composition_matrix(channels)
    pairs=[x for x in channels if x['supported_Coulomb_dimer']]
    labels=list('ABC')+[x['pair'] for x in pairs]+['ABC']
    S=[]
    for k,z in enumerate(pairs):
        i,j,other=z['labels']
        e=np.zeros(len(labels),dtype=int);e[[i,j]]=-1;e[k+3]=1
        V=np.zeros(len(labels),dtype=int);V[[other,k+3]]=-1;V[-1]=1
        S.append((e,V))
    S=np.array(S).reshape(-1,len(labels)).T
    assert np.all(comp@S==0)
    assert np.max(abs(m['charges'].T@comp@S))<1e-12
    return dict(species=labels,xyz_constituent_totals_rows=comp.tolist(),
                conserved_gauge_charge_per_species=(m['charges'].T@comp).tolist(),
                forward_reaction_columns=S.tolist(),
                order='for each attractive dimer in pair order, [monomers→dimer, dimer+third→ABC]. Reverse negatives of columns.',
                verified_exact_species_conservation=True,verified_gauge_charge_atol=1e-12)


def equilibrate(logK,comp,initial=None):
    nsp=comp.shape[1]; degree=comp.sum(axis=0)
    assert len(logK)==nsp
    logs=np.array(logK,dtype=float)
    reactlist=[np.flatnonzero(comp[r]) for r in range(3)]
    def f_jac(x):
        yy=logs+comp.T@x
        t=np.array([logsumexp(yy[r]) for r in reactlist])
        A=np.stack([np.exp(yy[r]-t[i])@comp[:,r].T for i,r in enumerate(reactlist)])
        return t,A
    if initial is None:
        # Tropical initialization: the dominant-species free energies must
        # respect n_s/n0 <= 1; max sum x avoids excessively depleted monomers.
        verts=[]
        for selected in itertools.combinations(range(nsp),3):
            D=comp.T[list(selected)]
            if abs(np.linalg.det(D))<.5:
                continue
            x=np.linalg.solve(D,-logs[list(selected)])
            if np.all(comp.T@x<=-logs+3e-10):
                verts.append(x)
        if not verts:
            raise RuntimeError('No feasible tropical vertex')
        scores=np.sum(verts,axis=1)
        initial=np.mean(np.asarray(verts)[scores>=scores.max()-1e-8],axis=0)
    sol=least_squares(lambda x:f_jac(x)[0],initial,jac=lambda x:f_jac(x)[1],
                      gtol=2e-12,ftol=2e-13,xtol=2e-13,max_nfev=3500)
    if np.max(np.abs(sol.fun))>1e-7:
        # The limit where almost every component is in identical ABC makes
        # sum x unique but differences nearly flat; use finite log bounds
        # with regularization and use scalings only to tolerance.
        sol=least_squares(lambda x:f_jac(x)[0],np.asarray(initial)-np.arange(3)*1e-3,
                          jac=lambda x:f_jac(x)[1],gtol=1e-15,ftol=1e-15,xtol=1e-15,max_nfev=10000)
    occ=np.exp(np.minimum(709.,logs+comp.T@sol.x))
    res=float(np.max(abs(comp@occ-1.)))
    assert res<2e-7,(logK,res,sol.x)
    return occ,res


def dilute_diagnostics(channels,m,T,n0):
    modes=m['charges']@np.linalg.cholesky(m['W'])
    n_natural=n0*HBARC**3
    mD2=4*np.pi*m['alpha']*n_natural*np.linalg.eigvalsh(modes.T@modes).max()/T
    debye=HBARC/np.sqrt(mD2)
    a_ws=(3./(4*np.pi*3*n0))**(1/3)
    charmax=max(max(x['dimer_radius_parameter_m'],HBARC*x['alpha_bind']/T)
                for x in channels if x['supported_Coulomb_dimer'])
    lng=1.5*np.log(2*np.pi/(m['me']*T))+3*np.log(HBARC)+np.log(n0)
    return dict(initial_atomic_phase_space_density=float(np.exp(lng)),
                initial_weak_plasma_proxy=float(m['alpha']*np.max(np.abs(m['G']))*HBARC/(a_ws*T)),
                initial_shortest_Debye_screening_length_m=float(debye),
                initial_Debye_over_largest_binary_radius_or_Coulomb_distance=float(debye/charmax),
                explanatory_note='Classical dilute-plasma proxy assuming free species at their given initial density. Does not calculate a plasma-screened spectrum, spin, higher Rydberg cutoff, or radiation opacity.')


def equilibrium_row(channels, rates, m, T, n0):
    comp=composition_matrix(channels)
    K=[0.]*3+[x['log_Saha_m3']+np.log(n0) for x in rates]
    pairs=[a for a in channels if a['supported_Coulomb_dimer']]
    no,res=equilibrate(K,comp[:,:-1])
    # Same total ground-state threshold independent of path: products of two
    # reduced masses are mA*mB*mC/Mtot. The below bracket only characterizes
    # possible ground-only thermal equilibrium if ABC really equilibrates.
    lo,hi=(-m['upper']*m['me']*m['alpha']**2,-m['lo']*m['me']*m['alpha']**2)
    a=pairs[0]
    mu1=a['relative_reduced_mass_eV']; mu2=a['ABC_second_step']['relative_reduced_mass_eV']
    prefix=_logsaha(mu1,0,T)+_logsaha(mu2,0,T)+2*np.log(n0)
    oo=[]; method_eq_max=0.
    for E in (lo,hi):
        occ,e=equilibrate(K+[prefix+E/T],comp)
        oo.append(occ.tolist()); method_eq_max=max(method_eq_max,e)
    return dict(T_eV=T,n0_per_constituent_m3=n0,ground_dimer_only_relative_abundances=no.tolist(),
                dilute_diagnostics=dilute_diagnostics(channels,m,T,n0),
                cond_ABC_ground_level_equilibrium_at_variational_E_ABC_upper=oo[0],
                cond_ABC_ground_level_equilibrium_at_HallPost_E_ABC_lower=oo[1],
                max_relative_constituent_error=max(res,method_eq_max),
                binding_interval_eV=[lo,hi])


def _binary_case(channels, rates, n0, age, blackbody):
    pairs=[x for x in channels if x['supported_Coulomb_dimer']]
    im=np.array([x['labels'][:2] for x in pairs])
    m=len(im)
    C=composition_matrix(channels)[:,3:-1]
    k=np.array([x['k_blackbody_stimulated_m3_s' if blackbody else 'k_spontaneous_m3_s'] for x in rates])*n0
    beta=np.array([x['blackbody_photoionization_s_inverse'] for x in rates]) if blackbody else np.zeros(m)
    scale=max(k.max(),beta.max(),1./age)
    kn=k/scale; bn=beta/scale
    end=age*scale
    def fh(t,d):
        f=1-C@d
        return kn*f[im[:,0]]*f[im[:,1]]-bn*d
    def jh(t,d):
        f=1-C@d
        return -kn[:,None]*(f[im[:,0],None]*C[im[:,1]]+f[im[:,1],None]*C[im[:,0]])-np.diag(bn)
    ts=np.array([0.]+sorted(set([end]+[float(x) for x in np.geomspace(max(1e-8,min(end,.1)),end,25)])))
    event=None
    reach=None
    if blackbody and np.all(beta>0):
        s_all=composition_matrix(channels)[:,:-1]
        K=[0.]*3+[v['log_Saha_m3']+np.log(n0) for v in rates]
        target_full,_=equilibrate(K,s_all)
        target=target_full[3:]
        def toward_eq(t,d):
            return np.max(abs(d-target)/(2e-22+abs(target)))-3e-7
        toward_eq.terminal=True
        toward_eq.direction=-1.
        event=toward_eq
    sol=solve_ivp(fh,(0,end),np.zeros(m),dense_output=True,events=event,
                  method='BDF',jac=jh,rtol=2e-8,atol=1e-23)
    assert sol.success,sol.message
    y=sol.sol(np.minimum(ts,sol.t[-1])).T
    if event is not None and len(sol.t_events[0]):
        reach=float(sol.t_events[0][0]/scale)
        y[ts>sol.t[-1]]=target
    f=1-y@C.T
    violation=max(0.,-float(min(f.min(),y.min())))
    assert violation<1e-8,(n0,age,k,beta,y.min(),f.min(),sol.t[-1],reach)
    if violation:
        # Keep displayed fractions physical without compromising constituent
        # conservation. Roundoff/BDF interpolation never exceeds this bound.
        y=np.maximum(y,0)
        y/=np.maximum(1.,(y@C.T).max(axis=1))[:,None]
        f=np.maximum(0.,1-y@C.T)
    return dict(raw_absolute_positivity_error_before_projection=violation,n_free_per_constituent_at_start_m3=n0,T_eV=rates[0]['T_eV'],blackbody_as_matter_T=blackbody,age_s=age,
                t_s=(ts/scale).tolist(),free_normalized=f.tolist(),dimers_normalized=y.tolist(),
                analytic_equilibrium_extension_after_t_s=reach,
                analytic_equilibrium_extension_note='Only used after all finite relative dimer abundances agree with independently solved Saha within 3e-7. Null means integrated to endpoint.',
                strict_ABC_normalized=0.,strict_ABC_reason='Second formation coefficients unknown and deliberately disabled; this zero is a network switch rather than a prediction that ABC does not form.',
                max_constituent_bookkeeping_error=float(np.max(abs(f+y@C.T-1))))


def run():
    mods=[model(a,b) for a,b in LABELS]+[model(LABELS[-1][0],LABELS[-1][1],True)]
    allchan=[]; allrate=[]; allnet=[]; allthermo=[]
    age=1e6*YEAR
    for m in mods:
        print('Starting',m['code'],flush=True)
        ch=reaction_channels(m); active=[x for x in ch if x['supported_Coulomb_dimer']]
        modelid=m['code']
        ch_info=dict(model_id=modelid,candidate=m['candidate'],eta=m['eta'],stage6_anchor=m['match_stage6'],
                     mass_eV=float(m['me']),alpha_EM=m['alpha'],bare_charge_vectors=m['charges'].tolist(),
                     K_inverse=m['W'].tolist(),electrostatic_Gram=m['G'].tolist(),
                     ABC_ground_interval_in_m0_alpha2=[m['lo'],m['upper']],ABC_interval_source=m['source'],channels=ch)
        allchan.append(ch_info)
        allrates=[]
        for z in active:
            zr=[]
            for T in TEMPS:
                rr=pair_rate(z['relative_reduced_mass_eV'],z['alpha_bind'],z['alpha_E1_radiation'],T)
                f=z['E1_ordinary_current_projection_fraction']
                rr['if_only_ordinary_aligned_blackbody_and_orthogonal_modes_empty']=dict(
                    stimulated_k_total_m3_s=rr['k_spontaneous_m3_s']+f*(rr['k_blackbody_stimulated_m3_s']-rr['k_spontaneous_m3_s']),
                    photoionization_rate_s_inverse=f*rr['blackbody_photoionization_s_inverse'],
                    operational_projection_fraction=f)
                zr.append(rr)
            allrates.append(dict(pair=z['pair'],rates=zr))
        R=list(zip(*[b['rates'] for b in allrates]))
        allrate.append(dict(model_id=modelid,pairs=allrates))
        eq=[]; traj=[]; cap=[]
        for T,ri in zip(TEMPS,R):
            print('Temperature',T,flush=True)
            for n0 in DENS:
                eq.append(equilibrium_row(ch,ri,m,T,n0))
            for n0 in (1e6,1e12):
                # Time/density are independent scenario inputs, not supply estimates.
                for bb in (False,True):
                    z=_binary_case(ch,ri,n0,age,bb)
                    traj.append(z)
            K1=np.array([x['k_spontaneous_m3_s'] for x in ri])
            K2max=np.array([_elastic_unitarity(x['ABC_second_step']['relative_reduced_mass_eV'],T) for x in active])
            for n0 in (1.,1e2,1e4,1e6,1e12):
                for horizon in (YEAR,age):
                    cap.append(dict(T_eV=T,n0_each_m3=n0,t=horizon,
                            strict_lower_fraction=0.,
                            no_inverse_sequential_two_step_S_fraction_upper=float(min(
                                1.,horizon*n0*K1.sum(),.5*(horizon*n0)**2*(K1@K2max))),
                            density_for_expected_first_step_collision_in_age_each_m3=(1/(horizon*K1)).tolist(),
                            density_for_any_first_step_bound_in_age_m3=float(1/(horizon*K1.sum())),
                            per_route_min_k2_for_half_conversion_of_held_dimers_at_constant_free_density_of_third_m3_s=float(np.log(2)/(horizon*n0)),
                            k2_per_channel_ceiling_m3_s=K2max.tolist()))
        allthermo.append(dict(model_id=modelid,relative_abundance_order=reactions(m,ch)['species'],cases=eq))
        allnet.append(dict(model_id=modelid, network=reactions(m,ch), measured_binary_network=traj, conditional_ABC_ceiling_scenarios=cap))
    return allchan,allrate,allnet,allthermo


def figure(rate,path):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    for n,m in enumerate(rate):
        col=f'C{n}'
        short=m['model_id'].replace('_canonical_c0','').replace('II_rank2_eta_','II:').replace('I_rank1_matched','I').replace('stage6_matched_II_eta1_c0p01','Stage VI')
        for z in m['pairs']:
            v=z['rates']; x=[s['T_eV'] for s in v]
            axes[0].loglog(x,[s['k_spontaneous_m3_s'] for s in v],'o-',color=col,lw=1.1,label=short+' '+z['pair'])
            photo=np.array([s['blackbody_photoionization_s_inverse'] for s in v])
            axes[1].loglog(x,np.where(photo>0,photo,np.nan),'o-',color=col,lw=1.)
    axes[0].set(ylabel='1s spontaneous k (m3/s)',xlabel='Matter temperature (eV)',title='Exact point-Coulomb dimer capture')
    axes[1].set(ylabel='Photoionization rate (1/s)',xlabel='Blackbody temperature (eV)',title='Ground dimer blackbody inverse')
    axes[0].legend(fontsize=6,ncol=2)
    for a in axes: a.grid(alpha=.3,which='both')
    fig.tight_layout();path.parent.mkdir(exist_ok=True,parents=True);fig.savefig(path,dpi=165);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--figure',type=Path,default=ROOT/'figures/stage7_recombination.png')
    args=p.parse_args()
    c,r,n,t=run()
    emit(args.output/'reaction_channels.json',dict(
        assumptions='Pure mana point-Coulomb, one constituent of each species, scalar long-range correction omitted in these binary Coulomb rates; one Stage VI matched vector benchmark distinct from three unmixed canonical comparisons. Bare masses fixed and massless gauge channels. No new forces or ad hoc stabilizers.',
        limits='Exact dimer binding in this leading Coulomb NR problem. Bound ABC thresholds are derived using rigorous lower and variational upper intervals; channel kinematics and partial unitarity do not compute the actual second-step matrix element.',
        models=c))
    emit(args.output/'recombination_rates.json',dict(
        assumptions='Leading electric dipole capture into 1s only, point Coulomb, classical Maxwell-Boltzmann incoming velocities, spin-degeneracy ratios one, all relevant massless vector modes at same assumed blackbody T in reverse calculation. Infinite optically thin or prescribed Planck bath; no collision dissociation, plasma screening, cascade, radiation trapping or abundance prediction.',
        derivation='Validated Stage V Stobbe/Milne. Relative κ=µ α_bind, T/B=τ. σ_PI=a² α_rad P(k/κ); σ_rec=a² α_rad α_bind² P(k/κ)(1+(k/κ)²)²/(2(k/κ)²). MB average by x=Ekin/T; independent photon-bath integral vs sum-of-species Saha. Extremely suppressed photo rates represented by a natural log even when floats underflow.',
        models=r))
    emit(args.output/'reaction_network.json',dict(
        assumptions='Constituent conservation, no plasma screening or crowding, no network beyond neutral ABC. 1 Myr and sample densities are scenario inputs. Exact two-body radiative rates under stated ground-only and dilute assumptions. ABC disabled in computed trajectories as its second-step amplitude is unknown.',
        ceiling='Irreversible optically thin sequential subset, initially only monomers: d_D/dt ≤ k1 n0²; d_ABC/dt ≤ sum K2upper n0 n_D; cumulative ≤ min(n0,sum(k1)n0² t, n0³ t² sum(k1 K2upper)/2). K2upper applies only modeled 1s-dimer+spectator p→ABC ground E1 partial. Direct three-body, excited cascades, collisions, medium and alternate multipoles are NOT bounded.',
        models=n))
    emit(args.output/'thermal_equilibrium.json',dict(
        assumptions='Ideal nondegenerate ground-only Saha with external same-temperature blackbody (non-vanishing forward and reverse when a channel reaches equilibrium). ABC entries are conditional on actual equilibration and two extremes of its energy interval, not an ABC prediction. Excited partition function needs plasma cutoff; no equilibration implied by existence or Saha. Abundances normalized to initial free density per species.',
        models=t))
    figure(r,args.figure)
    print('Complete models',len(r),'active dimer rows',[len(z['pairs']) for z in r],flush=True)


if __name__=='__main__':
    main()
