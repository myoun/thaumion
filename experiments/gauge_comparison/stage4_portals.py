"""Minimal massless-vector and scalar portal benchmark for fictional Thaumion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal, solve_banded
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq

from .stage2_svm import CASES, CoulombCG, _solve, run_case
from .stage3_response import gauge_terms

ROOT = Path("results/gauge_comparison")


def mixing(eps):
    """Return K, K⁻¹ and the map from old source to canonical source."""
    eps = np.asarray(eps,dtype=float)
    if eps.ndim!=1 or not np.isfinite(eps).all() or np.linalg.norm(eps)>=1:
        raise ValueError("Positive K requires finite vector with ||epsilon|| < 1")
    rank=len(eps)
    k=np.eye(rank+1)
    k[0,1:]=k[1:,0]=eps
    k_inv=np.linalg.inv(k)
    canonical=np.linalg.inv(np.linalg.cholesky(k))
    return k,k_inv,canonical


def physical_couplings(eps,Q):
    k,w,c=mixing(eps)
    j=np.zeros((len(Q)+1,len(eps)+1))
    j[0,0]=1.
    j[1:,1:]=Q
    g=j@w@j.T
    np.testing.assert_allclose(g,(j@c.T)@(j@c.T).T,rtol=1e-12,atol=1e-13)
    # Verify invariance independently in one noncanonical invertible basis.
    p=np.eye(len(eps)+1)
    p[0,-1]=.37
    p[-1,-1]=1.28
    np.testing.assert_allclose(g,(j@p)@np.linalg.solve(p.T@k@p,(j@p).T),atol=2e-13)
    return g


def _basis_source(case,eta,seed):
    q,g=gauge_terms(case,eta)
    out=run_case((0,1,2),(1,1,1),g,sizes=(36,72,108),seed=seed,
                 trial_batch=22,return_basis=True)
    return q,g,np.asarray(out['basis'])


def scalar_sources():
    cases=[]
    for case,eta in CASES:
        seeds=[]
        for seed in (733,1987):
            q,g,b=_basis_source(case,eta,seed)
            model=CoulombCG((0,1,2),(1,1,1),g)
            lad=[]
            for size in [36,72,108]:
                f=b[:size]
                S,H,T,_=model.kernels(f,f)
                E,c,*_=_solve(S,H)
                expect=[]; dd=[]
                for qi in q.T:
                    G=np.outer(qi,qi)
                    m=CoulombCG((0,1,2),(1,1,1),G)
                    _,h,tk,_=m.kernels(f,f)
                    V=h-tk
                    expect.append(float(c@V@c))
                    # δ ln Z_a = x → V_a(x)=exp(-x)V_a. At fixed widths,
                    # ∂E/∂x = -⟨V_a⟩, cross-check by new eigenvalues.
                    fd=[]
                    for delta in (.002,.001):
                        ep=_solve(S,H+np.expm1(-delta)*V)[0]
                        em=_solve(S,H+np.expm1(delta)*V)[0]
                        fd.append(float((ep-em)/(2*delta)))
                    dd.append(fd)
                err=np.max(np.abs(np.asarray(dd)[:,-1]+expect))
                assert err<2e-4
                lad.append(dict(basis=size, E=E,T=float(c@T@c), V_by_channel=expect,
                                minus_V_source=np.negative(expect).tolist(),
                                dE_dlogZ_stencil=dd, dE_stencil_abs_error=float(err),
                                virial_rel_residual=abs(2*(c@T@c)+sum(expect))/abs(E)))
            seeds.append(dict(seed=seed,ladder=lad))
        cases.append(dict(candidate=case,eta=eta,seeds=seeds))
    return cases


def attractive_shape(x, kind):
    if kind=="yukawa":
        return np.exp(-x)/x
    if kind=="frozen_H_1s":
        return np.exp(-2*x)*(1+1/x)
    raise ValueError(kind)


def halfline_zero_slope(strength,kind,rmax,x0,step,rtol):
    # Regular reduced radial solution: u=r-strength*r²/2+O(r³).
    def rhs(x,y):
        return (y[1], -strength*attractive_shape(x,kind)*y[0])
    sol=solve_ivp(rhs,(x0,rmax),(x0-strength*x0*x0/2,1-strength*x0),
                  rtol=rtol,atol=rtol*.1,max_step=step)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[1,-1]


def radial_box(strength,kind,rmax,h):
    # u(0)=u(rmax)=0; eigenspectrum of centered finite differences.
    n=round(rmax/h)
    x=np.linspace(0,rmax,n+1)[1:-1]
    a=2/h**2-strength*attractive_shape(x,kind)
    b=np.full(len(x)-1,-1/h**2)
    e,u=eigh_tridiagonal(a,b,select='i',select_range=(0,0))
    return dict(rmax=rmax, grid_step=h, energy=float(e[0]),
                rms=float(np.sqrt(np.dot(x*x,u[:,0]**2))),
                boundary_last_tenth_weight=float(np.sum(u[x>.9*rmax,0]**2)))


def radial_runs():
    cases=[]
    for kind in ("yukawa","frozen_H_1s"):
        threshold=[]
        for box,step,x0,rtol in ((20,.15,1e-5,2.e-9),(36,.08,4e-6,3.e-11),
                                  (60,.05,1e-6,1.e-12)):
            rhs=lambda lam: halfline_zero_slope(lam,kind,box,x0,step,rtol)
            threshold.append(dict(rmax=box,max_step=step,x0=x0,rtol=rtol,
                                  lambda_zero_slope=brentq(rhs,.01,4.,xtol=2e-11)))
        c=threshold[-1]['lambda_zero_slope']
        no_bound=1. if kind=="yukawa" else 4/3
        samples=[.3,no_bound,c*.98,c*1.02,c*1.15,c*1.6]
        cases.append(dict(profile=kind, lambda_no_binding_sufficient_strictly_below=no_bound,
                          threshold=threshold,
                          samples=[dict(lambda_attraction=s,box_ladder=[
                              radial_box(s,kind,box,h) for box,h in [(24,.04),(48,.025),(96,.0125)]
                          ]) for s in samples]))
    assert abs(cases[0]['threshold'][-1]['lambda_zero_slope']-2/1.1906122105)<4e-7
    return cases


def observation(logs, cw2=.77, beta0=9., alpha_s=.2):
    """Toy scales fixed reference energy; one-loop QCD with nf=3 and no thresholds."""
    y,w,g,v,f,me=logs
    return np.array([-np.log(cw2*np.exp(y)+(1-cw2)*np.exp(w)),
         -(2*np.pi/(beta0*alpha_s))*np.expm1(g)-me,-2*v+2*me,-f+2*me])


def interaction_response():
    # Columns are log changes of ZY, ZW, ZG, v, F and m_e.
    t=.77
    b=2*np.pi/(9*.2)
    A=np.array([[-t,-(1-t),0,0,0,0],[0,0,-b,0,0,-1],
                [0,0,0,-2,0,2],[0,0,0,0,-1,2]])
    samples={
        'single_scalar_demo': np.array([[1,1,1,.5,.3,.2]]).T,
        'two_scalar_correlated_demo': np.array([[1,.5,.1,0,.1,.2],[.4,.3,.7,.4,0,.1]]).T,
        'two_scalar_aligned_demo': np.array([[1,.5,.1,0,.1,.2],[2,1,.2,0,.2,.4]]).T,
        'four_independent_Wilson_directions_by_construction': np.eye(6)[:,[0,2,3,4]],
    }
    rows=[]
    for label,D in samples.items():
        J=A@D
        h=1e-5
        fd=np.column_stack([(observation(h*d)-observation(-h*d))/(2*h) for d in D.T])
        np.testing.assert_allclose(J,fd,rtol=2e-9,atol=1e-11)
        s=np.linalg.svd(J,compute_uv=False)
        k=int(np.sum(s>1e-10*s[0]))
        coh=np.linalg.svd(J/np.linalg.norm(A,axis=1)[:,None],compute_uv=False)
        rows.append(dict(label=label,log_Wilson_directions=D.tolist(),J=J.tolist(),
                         singular_values=s.tolist(),rank=k,
                         condition_number_identified_subspace=float(s[0]/s[k-1]),
                         observable_row_normalized_singular_values=coh.tolist(),
                         finite_difference_max_abs=float(np.max(abs(J-fd)))))
    return dict(observables=['alpha_em','Lambda_QCD/m_e','G_F*m_e^2','G_T*m_e^2'],
                G_T='Spin-2 gravitational coupling only, not a measured G including scalar forces.',
                logs=['Z_Y','Z_W','Z_G','v','F','m_e'],
                pivot=dict(cos_thetaW_squared=t,QCD_alpha_at_fixed_pivot=.2,beta0=9),
                note='Illustrative Wilson projections only, not a measured sensitivity matrix or derived microscopic portal. QCD is fixed-pivot one-loop with frozen thresholds. v and mass changes treated separately. Singular values and condition numbers depend on input scale.',
                linear_map=A.tolist(),rows=rows)


def vector_observables(static):
    rows=[]
    for case,eta in CASES:
        Q,_=gauge_terms(case,eta)
        sel=next(x for x in static['cases'] if x['candidate']==case and x['n']==3 and
                 x.get('selected_for_figures_and_comparison',False))
        chi=np.array(sel['ladder'][-1]['alpha_static'])
        directions={'channel0':[1.]}
        if Q.shape[1]==2:
            directions={'channel0':[1.,0.], 'channel1':[0.,1.],
                        'equal_projection':[1/np.sqrt(2),1/np.sqrt(2)]}
        for tag,d in directions.items():
            for norm in (1e-4,1e-3,1e-2,.1,.4):
                eps=norm*np.asarray(d)
                K,W,_=mixing(eps)
                g=physical_couplings(eps,Q)
                f=W[1:,0]
                c4=float(f@chi@f/2)
                rows.append(dict(candidate=case,direction=tag,epsilon_photon=eps.tolist(),
                    kinetic_min_eigenvalue=float(np.linalg.eigvalsh(K)[0]),
                    same_SM_charge_coulomb_ratio=float(g[0,0]),
                    Coulomb_SM_unit_to_ABC_in_geometric_coupling_units=g[0,1:].tolist(),
                    neutral_ABC_monopole=float(sum(g[0,1:])),
                    leading_induction_dimensionless_C4_per_ordinary_charge_squared_weak_probe=c4,
                    approximation='Stage III internal susceptibility held fixed. Corrections to internal Hamiltonian start at epsilon²; C4 is leading-small-epsilon response (not quantitative for large mixing). Unit ordinary charge and common gauge/energy scales used.'))
    return rows


def calibrated_frozen_atom_scan(vector,c):
    """Ratios only; calibrate visible Coulomb strength to alpha_EM first."""
    out=[]
    for row in vector:
        eps=np.asarray(row['epsilon_photon'])
        if np.linalg.norm(eps)>.011:
            continue  # weak mixing only in this illustrative map
        s=1-eps@eps
        matched_cross=np.asarray(row['Coulomb_SM_unit_to_ABC_in_geometric_coupling_units'])*np.sqrt(s)
        for alpha_ratio in (.1,1.,10.):
            for mu_ratio in (1.,10.,100.):
                x=matched_cross*np.sqrt(alpha_ratio)
                lam=2*mu_ratio*abs(x)
                out.append(dict(candidate=row['candidate'],direction=row['direction'],
                    epsilon_photon=eps.tolist(),alpha0_over_alpha_em=alpha_ratio,
                    reduced_mass_probe_atom_over_electron_proton=mu_ratio,
                    signed_cross_over_alpha_em=x.tolist(),lambda_by_ABC=lam.tolist(),
                    attractive_for_normal_hydrogen_negative_cross=(x<0).tolist(),
                    frozen_H_predicted_bound_for_attractive_sign=((x<0)&(lam>c)).tolist(),
                    frozen_H_rigorous_no_binding_by_Bargmann=(lam<4/3).tolist()))
    return out


def H_imaginary_response(omega, rmax, h):
    # Hydrogen 1s reduced radial u0=2 r exp(-r), angular <Y10|cosθ|Y00>=1/√3.
    r=np.arange(1,round(rmax/h),dtype=float)*h
    source=2*r*r*np.exp(-r)*np.sqrt(h/3)
    ab=np.empty((3,len(r)),dtype=complex)
    ab[[0,2]]=-.5/h**2
    base=1/h**2+1/r**2-1/r+.5
    def eval_at(w):
        ab[1]=base+1j*w
        return 2*np.vdot(source,solve_banded((1,1),ab,source,check_finite=False)).real
    return np.array([eval_at(w) for w in np.atleast_1d(omega)])


def neutral_dispersion(dynamic):
    """Isotropic nonretarded C6 for H and neutral ABC in matched toy units."""
    out=[]
    for case,eta in CASES:
        q,_=gauge_terms(case,eta)
        for d in dynamic['cases']:
            if d['candidate']!=case or d['n']!=3 or d['composition']!='ABC':
                continue
            de=[]; D=[]
            for block in d['final_blocks']:
                for record in block['records']:
                    v=np.zeros(q.shape[1])
                    v[block['channels']]=record['dipole_z']
                    de.append(record['gap_Ritz']);D.append(v)
            de=np.asarray(de)
            D=np.asarray(D)
            controls=[]
            for rmax,h,nodes in ((20,.04,64),(40,.02,96),(60,.01,128)):
                x,w=leggauss(nodes)
                x,w=(x+1)/2,w/2
                om=x/(1-x)
                alpha=H_imaginary_response(np.r_[0,om],rmax,h)
                assert abs(alpha[0]-4.5)<.005
                rho=(w/(1-x)**2*alpha[1:])@(2*de/(de*de+om[:,None]**2))
                coeff=3/np.pi * D.T@(rho[:,None]*D)
                # Fix visible self coupling; at eps=0, q_H=1 in common units.
                eps=.01
                controls.append(dict(rmax=rmax,step=h,quadrature_nodes=nodes,
                    alpha_H_zero=float(alpha[0]), C6_divided_by_epsilon_squared_tensor=coeff.tolist(),
                    C6_for_axis_epsilon_0p01=(np.diag(coeff)*eps**2/(1-eps**2)).tolist()))
            out.append(dict(candidate=case, seed=d['seed'], controls=controls,
                            mana_basis=[b['odd_basis_size'] for b in d['final_blocks']]))
    return out


def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def plot(dest,vector,radials,response,sources):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest.mkdir(parents=True,exist_ok=True)
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for tag in ('channel0','channel1','equal_projection'):
        rs=sorted([x for x in vector if x['candidate']=='II_rank2_eta_0.5' and x['direction']==tag],
                  key=lambda x:np.linalg.norm(x['epsilon_photon']))
        axs[0,0].loglog([np.linalg.norm(x['epsilon_photon']) for x in rs],
           [x['leading_induction_dimensionless_C4_per_ordinary_charge_squared_weak_probe'] for x in rs],'o-',label=tag)
    axs[0,0].set(xlabel='Photon mixing norm',ylabel='Induction C4 / source charge squared',
                 title='Neutral ABC, weak-probe approximation')
    axs[0,0].legend()
    for rr in radials:
        axs[0,1].plot([x['lambda_attraction'] for x in rr['samples']],
              [x['box_ladder'][-1]['energy'] for x in rr['samples']],'o-',label=rr['profile'])
        axs[0,1].axvline(rr['threshold'][-1]['lambda_zero_slope'],alpha=.35,ls=':')
    axs[0,1].axhline(0,color='0.5',lw=1)
    axs[0,1].set(xlabel='Attractive coupling lambda',ylabel='Finite-box energy',
                 title='Two-constituent toy channels')
    axs[0,1].legend()
    gg=[s['seeds'][0]['ladder'][-1]['minus_V_source'] for s in sources]
    for ch in (0,1):
        val=[x[ch] if ch<len(x) else np.nan for x in gg]
        axs[1,0].plot(range(5),val,'o-',label=f'Channel {ch}')
    axs[1,0].set_xticks(range(5),['I','II .25','II .5','II 1','II 2'])
    axs[1,0].set(ylabel='dE / d ln Z',title='ABC internal scalar sensitivity')
    axs[1,0].legend()
    for i,r in enumerate(response['rows']):
        v=np.array(r['singular_values'])
        axs[1,1].scatter(i+np.zeros(np.sum(v>1e-10)),v[v>1e-10])
    axs[1,1].set_xticks(range(4),['1 scalar','2 scalars','2 aligned','4 input axes'])
    axs[1,1].set(ylabel='Nonzero singular value',title='Illustration, not derived portal couplings')
    for ax in axs.flat:
        ax.grid(alpha=.2)
    fig.savefig(dest/'stage4_portal_benchmarks.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    a=p.parse_args()
    stat=json.loads((a.root/'emergent_properties/static_response.json').read_text())
    vector=vector_observables(stat)
    dynamic=json.loads((a.root/'emergent_properties/dynamic_response.json').read_text())
    dispersion=neutral_dispersion(dynamic)
    scalar=scalar_sources()
    radial=radial_runs()
    rank=interaction_response()
    dest=a.root/'portals'
    dump(dest/'kinetic_mixing.json',dict(
        model='IR massless photon and r massless Abelian mana fields. epsilon_IR = cos(thetaW) epsilon_Y at tree level; effects of massive Z are not included.',
        consistency='K=[[1,eps^T],[eps,I]], positive iff eps⋅eps<1. All pair factors q_i^T K^-1 q_j invariant under real invertible field basis changes. Physical Coulomb coefficients proportional to this bilinear, charges need consistent canonical normalization.',
        rows=vector))
    dump(dest/'scalar_portals.json',dict(
        no_bare_mana_mass_variation='All matter masses held fixed in the actual Ritz derivative. No rest-mass charge included. If bare masses also depend on phi, mass and threshold derivatives must be added.',
        sign_convention='Composite scalar monopole g_C = dM_C/dphi in L=-M_C(phi) psi-bar psi. Here output is partial dE/d ln Z_a; multiply by d ln Z_a/dphi. Leading attractive exchange for g_C*g_D>0.',
        cases=scalar))
    dump(dest/'ordinary_matter_binding.json',dict(
        caution='Toy central 2-body/frozen-atom Hamiltonians, not fully dynamical ordinary-mana bound matter. Static negative energy does not imply radiative capture. Box eigenenergies above zero are not bound; near threshold a slope calculation avoids boxing out a shallow state.',
        yukawa='x=m_phi*r, energy E*2mu/m_phi², lambda=2mu*g/m_phi for V=-g exp(-m_phi r)/r; g=g1*g2/(4pi). Composite pointlike approximation requires size << range and bound-state length.',
        frozen_H_1s='x=r/a_B; test charge interacts with the spherically averaged H(1s) electrostatic density. E*2mu*a_B², lambda=2mu*a_B*abs(g_cross). No exchange, atom relaxation, polarization tail, rearrangement, or other gauge/scalar channels.',
        point_Coulomb='Oppositely signed elementary monopoles, unscreened: E0=-mu*g_cross²/2, a=1/(mu*abs(g_cross)); not the neutral atomic case.',
        radial_cases=radial,
        neutral_H_ABC_dispersion=dict(method='Second-order nonretarded dipole interaction; C6=(3/pi) integral dω α_H(iω) f^T χ_ABC(iω) f for two isotropic ground states.',
            normalization='Matched toy scales only: μ_e-p=m0, α_em=α0. Fixed measured visible self Coulomb, weak O(eps²) dispersion with prior portal-free ABC spectra. Internal spectra are not recomputed in ordinary-sector presence.',
            caution='Large separation relative to both sizes, small compared to retardation scale. Derived -C6/R^6 tail is not valid at the origin and does not imply a bound neutral pair. No continuum capture.', rows=dispersion),
        weak_mixing_calibration='Visible alpha_EM fixed by rescaling its bare current by sqrt(1-|eps|²); g_cross/alpha_EM = -sqrt(alpha0/alpha_EM) eps dot Q /sqrt(1-|eps|²). Parameters below are arbitrary dimensionless scenario ratios, not experimentally allowed ranges.',
        calibrated_frozen_atom_scan=calibrated_frozen_atom_scan(vector,radial[1]['threshold'][-1]['lambda_zero_slope'])))
    dump(dest/'interaction_response.json',rank)
    dump(dest/'parameter_constraints.json',dict(
         scope='Internal tree-level and numerical model consistency only. No empirical exclusion window, absolute parameters or natural abundance determined.',
         vector_positive='||epsilon_Y|| < 1 in the assumed UV electroweak kinetic normalization (not merely an IR condition). Scalar-dependent K must stay positive throughout used field range.',
         low_energy='E << m_Z and EFT cutoff for photon-only result. Perturbative range requires |delta ln Z_i| small. Equal-mass NR trimer results also require characteristic velocities << c.',
         scalar='Canonical scalar kinetic positive, K(phi)>0 and local scalar vacuum Hessian nonnegative; F(phi)>0 and Einstein-frame kinetic positive. Tree/local tests do not address radiative naturalness or global vacuum.',
         binding='Yukawa attraction yields numerical ground threshold lambda_c in ordinary_matter_binding.json; attachment also needs energy/momentum sink. Independent ordinary atomic/chemical constraints not tested.',
         visibility='Need natural abundance, deposit morphology, lifetime, and ordinary response at one common coupling point; no medievally discoverable phenomenon authenticated.'))
    plot(a.root/'figures',vector,radial,rank,scalar)


if __name__=='__main__':
    main()
