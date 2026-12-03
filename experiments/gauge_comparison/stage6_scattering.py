"""H + ABC elastic projection, long-range portals, and explicit core uncertainty.

Short-range baseline: first-order direct Coulomb folding of hydrogen 1s and
the Stage V mixed-portal ABC correlated-Gaussian ground-state density.
Second order dispersion is used solely outside overlap; no fabricated
potential is inserted to make the neutral pair bind.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import erfc, roots_genlaguerre

from .stage5_mixed import ALL, MixedCG, breaks, calibrated_portal, name, _cert
from .stage2_svm import _solve

RES=Path('results/gauge_comparison')
FIG=RES/'figures/stage6/scattering.png'
MIX=RES/'mixed_matter'
RAW=RES/'portals/stage5_mixed_raw.json'
DISP=RES/'portals/ordinary_matter_binding.json'
ME=510998.95069
MP=938272088.16
ALPHA=1/137.035999177
EUNIT=ME*ALPHA**2
INV_LENGTH=ME*ALPHA
HBARC=1.973269804e-7
MUS=(MP+ME)*3*ME/(MP+ME+3*ME)/ME
GP_H_MASS=938783073.5117128
GP_H_DLN_PER_TEV=np.array([0.139265172,0.924095005])


def smooth(x,a,b):
    t=np.clip((x-a)/(b-a),0.,1.)
    return t*t*(3-2*t)


def atomic_density_and_sources(root,eta=1.,c=F(1,100),bins=980,nquad=30,proto=MP):
    mm=(proto/ME,1.,1.,1.,1.)
    v,meta=calibrated_portal(eta,c)
    case='II_rank2_eta_'+f'{eta:g}'
    raw=json.loads((root/RAW).read_text())
    item=next(q['result'] for q in raw['rows'] if q['definition']==[case,eta,'toy_mu_matched',str(float(c)).lstrip('0'),'1',0]
              and q['result']['label']=='ABC')
    b=np.asarray(item['basis'])
    model=MixedCG((2,3,4),mm,v)
    S,H,_,_=model.kernels(b,b)
    en,f,*_=_solve(S,H)
    w=(f[:,None]*S*f[None,:]).ravel()
    w/=w.sum()
    cov=np.linalg.inv(b[:,None]+b[None,:]).reshape(-1,2,2)
    mean_mana=np.vstack((np.eye(2),np.zeros((1,2))))-1/3
    var=np.einsum('ai,nij,aj->an',mean_mana,cov,mean_mana)
    fit_rms=np.sqrt(3*(var@w))
    rho_cross=np.asarray(v,dtype=float)[:2,2:]
    assert np.sum(rho_cross,axis=0).max()<1e-12 and np.max(abs(rho_cross.sum(axis=1)))<1e-12
    mured=proto/(proto+ME)
    bH=(1/mured)*np.asarray([ME,proto])/(2*(proto+ME))
    nodes,wn=roots_genlaguerre(nquad,1.)
    sig=[]; wk=[]
    for i in range(2):
        for j in range(3):
            sig.append(np.sqrt(var[j,:,None]+2*bH[i]**2*nodes[None,:]).ravel())
            wk.append((rho_cross[i,j]*w[:,None]*wn[None,:]).ravel())
    # Before discarding signs, use either neutral subsystem to pair each
    # erfc kernel with a reference of opposite charge. Monotonicity in
    # width makes the signed-kernel integral exactly proportional to the
    # absolute difference of widths, with no pointwise numerical proof.
    sigm=np.asarray(sig).reshape(2,3,-1)
    wp=(w[:,None]*wn[None,:]).ravel()
    ordinary_cancel=float(np.sum(np.abs(rho_cross[0,:,None]*wp[None,:])*
                          np.abs(sigm[0]-sigm[1])))
    mana_cancel=float(np.sum(np.abs(rho_cross[:,:,None]*wp[None,None,:])*
                      np.abs(sigm-sigm[:,0:1])))
    sig=np.concatenate(sig); weights=np.concatenate(wk)
    assert abs(weights.sum())<1e-12
    pref=np.sqrt(2/np.pi)*2*MUS
    fold_bounds={'no_neutral_cancellation':float(np.sum(abs(weights)*sig)*pref),
                 'use_ordinary_neutrality':float(ordinary_cancel*pref),
                 'use_mana_neutrality':float(mana_cancel*pref)}
    analytic_bound=min(fold_bounds.values())
    edges=np.linspace(np.log(sig.min()),np.log(sig.max())+1e-14,bins+1)
    logwidth=np.log(sig)
    logs=(edges[1:]+edges[:-1])/2
    indices=np.clip(np.searchsorted(edges,logwidth,side='right')-1,0,bins-1)
    delta=logwidth-logs[indices]
    bm=np.bincount(indices,weights=weights,minlength=bins)
    b1=np.bincount(indices,weights=weights*delta,minlength=bins)
    b2=np.bincount(indices,weights=weights*delta**2,minlength=bins)
    centers=np.exp(logs)
    def fold(x):
        a=np.asarray(x)
        z=a.reshape(-1)
        rr=np.empty(z.size)
        pos=z>1e-10
        y=z[pos,None]/centers
        yp=np.sqrt(2/np.pi)*y*np.exp(-y*y/2)
        rr[pos]=-(erfc(y/np.sqrt(2))@bm + yp@b1 + .5*(yp*(y*y-1))@b2)/z[pos]
        rr[~pos]=np.sqrt(2/np.pi)*np.sum(weights/sig)
        if a.ndim==0:return float(rr[0])
        return rr.reshape(a.shape)
    x=np.array([.04,.25,.6,1.2,2.5,6.])
    exact=np.asarray([-float(weights@erfc(r/(np.sqrt(2)*sig)))/r for r in x])
    fold_err=float(np.max(abs(exact-fold(x))))
    K=np.asarray(meta['K'])
    J=np.asarray(meta['bare_current_matrix_dimensionless'])
    Ki=np.linalg.inv(K)
    eps=np.asarray(meta['epsilon_vector'])
    # Scalar kinetic metric is identity. Gauge kinetic matrix differs, since
    # the calibrated photon-mana mixing remains in the latter.
    dlnalpha=np.array([1.,.2])*1e-12
    dlnlambda=np.array([.15,1.])*1e-12
    dln_mp=.923*dlnlambda
    QH_rest=proto*dln_mp
    EH=-mured*EUNIT/2
    QH_bind=EH*(2*dlnalpha +(1-mured)*dln_mp)
    QH_independent=QH_rest+QH_bind
    QH=GP_H_MASS*GP_H_DLN_PER_TEV*1e-12
    inv_r=[]
    for i,j in combinations(range(3),2):
        d=mean_mana[i]-mean_mana[j]
        delta=np.einsum('i,nij,j->n',d,cov,d)
        inv_r.append(float(w@np.sqrt(2/np.pi/delta)))
    QM=[]
    egrad=[]
    for a in range(2):
        dZa=np.zeros(2); dZa[a]=1e-12
        dK0=-(1-eps@eps)*dlnalpha[a] - (eps*eps)@dZa
        dK=np.diag(np.r_[dK0,dZa])
        dG=-J@Ki@dK@Ki@J.T
        assert abs(dG[0,0]-dlnalpha[a])<1e-24
        derivative=float(sum(dG[i+2,j+2]*inv_r[k] for k,(i,j) in enumerate(combinations(range(3),2)))*EUNIT)
        QM.append(derivative)
        egrad.append(dG[2:,2:].tolist())
    qMan=np.asarray(QM)
    disp=json.loads((root/DISP).read_text())['neutral_H_ABC_dispersion']['rows']
    cmp=[z['controls'][-1]['C6_divided_by_epsilon_squared_tensor'][0][0] for z in disp if z['candidate']==case]
    normalized_c6=float(np.mean(cmp))*eps[0]**2/(1-eps@eps)
    r_overlap=max(4./mured,4*max(fit_rms))
    src={'physical_constants':{'m_e_eV':ME,'m_p_eV':proto,'alpha':ALPHA,'hbar_c_eVm':HBARC,
                              'length_unit_m':HBARC/INV_LENGTH,'energy_unit_eV':EUNIT},
         'candidate':case,'eta':eta,'portal_c':float(c),'gauge_K':K.tolist(),'epsilon':eps.tolist(),
         'scalar_kinetic_metric':[[1.,0.],[0.,1.]],
         'ordinary_alpha_derivative_per_eV':dlnalpha.tolist(),
         'Lambda_derivative_per_eV':dlnlambda.tolist(),
         'atom_rest_Q_Lambda_only_control':QH_rest.tolist(),'atom_binding_Q_control':QH_bind.tolist(),
         'atom_total_Q_independent_simplified_control':QH_independent.tolist(),'atom_total_Q':QH.tolist(),
         'atom_total_Q_source':'Common Stage VI GP matched low-energy H response; includes the full selected mass slopes rather than just the Lambda normalization term.',
         'atom_matched_mass_eV':GP_H_MASS,'atom_matched_dln_mass_per_TeV':GP_H_DLN_PER_TEV.tolist(),
         'ABC_binding_only_Q':qMan.tolist(),'ABC_bare_mass_contribution_assumed_zero':True,
         'ABC_Ritz_upper':float(en),'ABC_mean_inverse_pairs':inv_r,'d_pair_Gram_per_eV':egrad,
         'ABC_constituent_COM_rms':fit_rms.tolist(),'r_overlap_a0':float(r_overlap),
         'fold_abs_bargmann_integral_bound':analytic_bound,
         'fold_analytic_bound_refinements':fold_bounds,'fold_histogram_vs_exact_max_abs_error':fold_err,
         'direct_fold_radial_r2_moment_exact_gaussian_quadrature':float(-.5*weights@(sig*sig)),
         'first_Born_cancellation':'For neutral direct fold, both charge monopoles vanish, so the zero-wave-number Fourier transform of the direct Coulomb fold vanishes.' ,
         'dispersion_reused_StageIV_C6_per_epsilon2':cmp,'C6':normalized_c6,
         'matched_units_conversion':'The all-equal ABC trimer dimensionless Hamiltonian is unchanged when the common mass reference is set to m_e. Stage IV H response at mu=1 is used as the leading matched approximation (actual mu_ep/m_e=0.999456). Portal correction to this dipole dispersion is higher order in epsilon.'}
    return fold,src,mm,v


def radial(fun,lo,hi,k2,initial,rtol=3e-10,atol=1e-12,max_step=.6):
    r=solve_ivp(lambda x,z:(z[1],(fun(x)-k2)*z[0]),(lo,hi),initial,
                rtol=rtol,atol=atol,max_step=max_step,method='DOP853')
    assert r.success
    return r.y[:,-1],r.y[0]


def kcot(y,k,R):
    s,c=np.sin(k*R),np.cos(k*R)
    u,up=y
    tan=(k*c*u-s*up)/(k*s*u+c*up)
    return k/tan


def scattering(fun,start,R,initial,ks,scale=1.,tol=3e-10,step=.6):
    y,z=radial(fun,start,R,0.,initial,rtol=tol,max_step=step)
    a=R-y[0]/y[1]
    rows=[]
    for k in ks:
        y,_=radial(fun,start,R,k*k,initial,rtol=tol,max_step=step)
        K=kcot(y,k,R)
        delta=float(np.arctan2(k,K))
        delta=float((delta+np.pi/2)%np.pi-np.pi/2)
        rows.append({'k_a0_inv':k*scale,'phase_rad_mod_pi':delta,'kcot_a0_inv':K*scale,
                     'cross_section_a0_sq':4*np.pi/(k*k+K*K)/scale**2})
    # k scaled into dimensionless integration coordinates for conditioning.
    cut=5
    x=np.array(ks[:cut])**2
    K=np.array([r['kcot_a0_inv']/scale for r in rows[:cut]])
    slope,intercept=np.polyfit(x,K,1)
    slope2,ic2=np.polyfit(x[:-1],K[:-1],1)
    er=2*slope/scale
    for r in rows:
        r['collision_energy_eV']=r['k_a0_inv']**2*EUNIT/(2*MUS)
        r['cross_section_m2']=r['cross_section_a0_sq']*(HBARC/INV_LENGTH)**2
    return {'scattering_length_a0':float(a/scale),'scattering_length_m':float(a/scale)*HBARC/INV_LENGTH,
            'zero_energy_cross_section_m2':float(4*np.pi*(a/scale*HBARC/INV_LENGTH)**2),
            'effective_range_a0':float(er),
            'effective_range_trimmed_k_window_a0':float(2*slope2/scale),
            'ere_intercept_relative_error_vs_zero_energy':float(abs(intercept*a+1)),
            'zero_energy_nodes':int(np.count_nonzero(np.signbit(z[1:])!=np.signbit(z[:-1]))),
            'phases':rows}


def jost(fun,k,start,R,initial,match,virtual=False,tol=5e-10):
    y,_=radial(fun,start,match,-k*k,initial,rtol=tol,max_step=.35)
    dy=k if virtual else -k
    z,_=radial(fun,R,match,-k*k,[1.,dy],rtol=tol,max_step=.35)
    return float(np.linalg.det(np.array([y,z]))/(np.linalg.norm(y)*np.linalg.norm(z)))


def poles(fun,start,R,initial,match,grid,scale=1.,rtol=5e-10):
    answer=[]
    for virtual in (False,True):
        m=lambda k:jost(fun,k,start,R,initial,match,virtual=virtual,tol=rtol)
        yy=[m(k) for k in grid]
        ans=[]
        for x,y,fx,fy in zip(grid[:-1],grid[1:],yy[:-1],yy[1:]):
            if fx*fy<0:
                k=brentq(m,x,y,xtol=3e-11)
                independence=jost(fun,k,start,R,initial,match*1.35,virtual=virtual,tol=rtol*.3)
                if abs(independence)<2e-6:
                    ans.append({'kind':'virtual' if virtual else 'bound','kappa_a0_inv':k*scale,
                        'negative_pole_energy_in_me_alpha2':-(k*scale)**2/(2*MUS),
                        'negative_pole_energy_eV':-(k*scale)**2/(2*MUS)*EUNIT,
                        'second_matching_point_Jost_residual':independence})
        answer.extend(ans)
    return answer


def calibrate():
    # Full spherical well radius=1 in -u''+Uu. At k=i*kappa, q cot(q)=-/+kappa.
    out={}
    free=lambda x:0.
    y,_=radial(free,0.,4.,0.,[0.,1.])
    assert abs(4-y[0]/y[1])<1e-12
    out['free_a_abs_error']=abs(4-y[0]/y[1])
    for d,label in ((2.6,'bound'),(2.35,'virtual')):
        def V(r):return -d if r<1 else 0.
        def expected(k):
            q=np.sqrt(d-k*k)
            return q/np.tan(q)+(k if label=='bound' else -k)
        target=brentq(expected,0,.4)
        grid=np.r_[0,np.geomspace(1e-4,.35,19)]
        p=poles(V,0.,8.,[0.,1.],1.7,grid)
        val=next(r['kappa_a0_inv'] for r in p if r['kind']==label)
        assert abs(val-target)<3e-8
        u,_=radial(V,0.,5.,0.,[0.,1.])
        al=5-u[0]/u[1]
        exact=1-np.tan(np.sqrt(d))/np.sqrt(d)
        assert abs(al-exact)<2e-6
        out[label]={'kappa_exact':target,'kappa_Jost':val,'a_exact':exact,'a_computed':al}
    return out


def threshold_audit(mm,v,source):
    # Compute all floor brackets at the exact mass ratios used for projection.
    # The lowest route uses an accurate variational ABC with exactly hydrogen.
    mm=tuple(F(str(z)) for z in mm)
    table={}
    for n in range(1,5):
        for sub in combinations(ALL,n):
            f,proof=_cert(sub,mm,v)
            table[sub]=(f,proof['method'])
    neutral=((0,1),(2,3,4))
    pe=-float(mm[0]*mm[1]/(mm[0]+mm[1]))/2
    upper=pe+source['ABC_Ritz_upper']
    out=[]
    for subset in breaks(ALL):
        if len(subset)<2: continue
        floor=sum(table[s][0] for s in subset)
        out.append({'parts':list(map(name,subset)),'lower_exact':str(floor),'lower':float(floor)})
    rival=min((r for r in out if r['parts']!=['pe','ABC']),key=lambda r:r['lower'])
    return {'parent_threshold_upper':upper,'rival_threshold_rigorous_floor':rival,
            'rival_floor_minus_H_ABC_upper':rival['lower']-upper,
            'electromagnetic_transfer_or_rearrangement_threshold_resolved':
                rival['lower']>upper,'all_51_partitions':out,
            'note':'Coulomb-only thresholds, with rationalized physical mass inputs; scalar tails are not included in the fewbody variational floor. Rearrangement assigned only when a rival floor lies above the parent upper.'}


def case(root,eta,c=F(1,100),bins=980,nquad=30,Rcut=60,rtol=3e-10):
    f,src,mm,v=atomic_density_and_sources(root,eta,c,bins,nquad)
    outx=src['r_overlap_a0']
    shapeR=np.r_[np.linspace(0.,7.,1150,endpoint=False),np.linspace(7.,Rcut,390)]
    long_f=PchipInterpolator(shapeR,f(shapeR),extrapolate=False)
    C6=src['C6']
    # Nontuned envelope: rays matching at different radii remain diagnostic.
    def vector(x,Rd=outx):
        return ((float(long_f(x)) if x<=Rcut else 0.) -
                 (C6*smooth(x,Rd,1.5*Rd)/x**6 if x>Rd else 0.))
    # Scalar point approximation is switched on only outside folded overlap.
    mphi=np.array([1e-6,3e-6])
    beta=mphi/INV_LENGTH
    Aq=np.asarray(src['atom_total_Q'])*np.asarray(src['ABC_binding_only_Q'])/(4*np.pi*ALPHA)
    lam=2*MUS*Aq/beta
    ks=np.array([.0008,.0015,.003,.006,.01,.02,.04,.07,.1])
    vector_result=scattering(lambda x:2*MUS*vector(x),0.,Rcut,[0.,1.],ks,step=.3,tol=rtol)
    scalar_root_bound=float(np.sum(np.maximum(0.,lam)))
    dv_bound=float(2*MUS*C6/(4*outx**4))
    folded_bound=src['fold_abs_bargmann_integral_bound']
    combined_bound=scalar_root_bound+dv_bound+folded_bound
    def full_core(x,Rd=outx,fac=1.):
        s=smooth(x,outx,1.5*outx)
        scalar=-s*sum(Aq*np.exp(-beta*x))/x if x>0 else 0.
        return 2*MUS*(vector(x,Rd)+fac*scalar)
    def long_run(a,fac=1.,scan=False):
        beta0=beta[0]; start=Rcut*beta0
        uu=lambda x:-2*MUS*fac*float(np.dot(Aq,np.exp(-beta/beta0*x)))/(beta0*x)
        inp=[start-a*beta0,1.]
        K=np.array([.003,.007,.013,.023,.04,.07,.12,.2,.35,.6])
        ans=scattering(uu,start,42.,inp,K,scale=beta0,tol=rtol)
        y0,_=radial(uu,start,52.,0.,inp,rtol=rtol*.3,max_step=.35)
        a2=(52-y0[0]/y0[1])/beta0
        ans['a_refinement_52_vs_42_relative']=float(abs(a2-ans['scattering_length_a0'])/max(1.,abs(a2)))
        if scan:
            kgrid=np.r_[0.,np.geomspace(2e-5,.24,17)]
            ans['searched_poles']=poles(uu,start,42.,inp,3.,kgrid,scale=beta0,rtol=rtol)
            ans['virtual_search_kappa_over_beta_min_max']=float(kgrid[-1])
        return ans
    a0,_=radial(full_core,0.,Rcut,0.,[0.,1.],rtol=rtol,max_step=.18)
    a_core=Rcut-a0[0]/a0[1]
    combined=long_run(a_core,scan=True)
    scalar=long_run(0.)
    asum_born=-float(np.dot(2*MUS*Aq,1/(beta*beta)))
    sensitivity=[]
    for factor in (1.,1.5,3.):
        u,_=radial(lambda r:full_core(r,Rd=outx*factor),0.,Rcut,0.,[0.,1.],rtol=rtol,max_step=.18)
        aa=Rcut-u[0]/u[1]
        sensitivity.append({'dispersion_switch_start_over_overlap':factor,'core_scattering_length_a0':float(aa),
                           'total_scattering_length_a0':long_run(aa)['scattering_length_a0']})
    # UV ignorance: general matching log derivative at outer edge of actual
    # projected calculation. No new physical core potential is fitted.
    short=[]
    for ell in (float('inf'),1.,.001,-.001):
        aa=Rcut if not np.isfinite(ell) else Rcut*(1-1/ell)
        sc=long_run(aa)
        short.append({'log_derivative_at_Rcut_times_Rcut':ell if np.isfinite(ell) else None,
                      'equivalent_core_a_a0':aa,'scattering_length_a0':sc['scattering_length_a0']})
    # Deliberate near-pole UV fine tuning: a short-core Robin parameter could
    # produce a pole regardless of the weak long attraction. Show it, but not
    # as a physical prediction or fitted short-range behavior.
    beta0=beta[0]; start=Rcut*beta0
    uu=lambda x:-2*MUS*float(np.dot(Aq,np.exp(-beta/beta0*x)))/(beta0*x)
    a_branch=[]
    for ip in (-.008,.008):
        Y,_=radial(uu,42.,start,-ip*ip,[1.,-ip],rtol=rtol,max_step=.3)
        aa=(start-Y[0]/Y[1])/beta0
        ans=long_run(aa,scan=True)
        a_branch.append({'illustrative_target_kappa_signed_over_beta_min':ip,
                       'unknown_core_equivalent_scattering_length_a0':float(aa),
                       'required_Rcut_uprime_over_u':float(Rcut/(Rcut-aa)),
                       'predicted_pole_list_for_that_BC':ans['searched_poles'],
                       'total_a_a0':ans['scattering_length_a0']})
    assert combined['a_refinement_52_vs_42_relative']<5e-4
    if combined_bound<1:
        assert not any(x['kind']=='bound' for x in combined['searched_poles'])
    return {'source':src,'scalar':{'masses_eV':mphi.tolist(),'range_m':(HBARC/mphi).tolist(),
                     'lambda_signed_2mu_alpha_s_over_m':lam.tolist(),'coupling_alpha_s':(Aq*ALPHA).tolist(),
                     'a_Born_a0':asum_born,'point_source_only_beyond_overlap':True},
        'vector':vector_result,'scalar_only':scalar,'combined':combined,
        'candidate_conditional_no_s_bound_Bargmann':bool(combined_bound<1),
        'Bargmann_upper_contributions':{'fold_triangle_bound':folded_bound,'dispersion_outer_bound':dv_bound,
                     'scalar_positive_lambda_sum':scalar_root_bound,'total_bound':combined_bound},
        'controls':{'C6_matching_sensitivity':sensitivity,'unknown_short_core_examples':short,
                    'near_pole_tuned_boundary_not_prediction':a_branch,
                    'omitted_vector_C6_moment_bound_beyond_Rcut':float(2*MUS*C6/(4*Rcut**4)),
                    'outer_match_Rcut_a0':Rcut,'fold_histogram_bins':bins,'fold_quadrature_nodes':nquad},
        'threshold_audit':threshold_audit(mm,v,src)}


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda x: x.item())+'\n')
    tmp.replace(path)


def plot(path,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for r in rows:
        label=r['source']['candidate']
        b=r['combined']['phases']
        axes[0].loglog([s['k_a0_inv'] for s in b],[s['cross_section_a0_sq'] for s in b],
                       'o-',label=label)
    axes[0].set(xlabel='Wave number (1/a0)',ylabel='Elastic cross section (a0^2)',title='Mixed scalar + vector projection')
    axes[0].legend()
    v=[r['Bargmann_upper_contributions']['total_bound'] for r in rows]
    axes[1].bar([r['source']['candidate'].replace('II_rank2_','II ') for r in rows],v)
    axes[1].axhline(1,color='gray',ls='--',label='No-state bound if less than 1')
    axes[1].set(title='Specific projected Hamiltonian',ylabel='Upper bound on negative potential moment')
    axes[1].legend()
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    opt=p.parse_args()
    root=opt.root
    tests=calibrate()
    print('calibration',tests,flush=True)
    rows=[]
    for eta in (1.,.5):
        r=case(root,eta)
        rows.append(r)
        print('case',eta,r['combined']['scattering_length_a0'],r['combined']['searched_poles'],
              r['Bargmann_upper_contributions'],r['threshold_audit']['rival_floor_minus_H_ABC_upper'],flush=True)
    # Tightened density-grid/outer-match control at the common eta=1 anchor.
    base=rows[0]
    f,src,*_=atomic_density_and_sources(root,1.,bins=1650,nquad=46)
    R=85
    grid=np.r_[np.linspace(0.,7.,2200,endpoint=False),np.linspace(7.,R,850)]
    ff=PchipInterpolator(grid,f(grid))
    ov=src['r_overlap_a0']
    z,_=radial(lambda t:2*MUS*(float(ff(t))-
               (src['C6']*smooth(t,ov,1.5*ov)/t**6 if t>ov else 0.)),
               0.,R,0.,[0.,1.],rtol=1e-11,max_step=.15)
    fine=R-z[0]/z[1]
    assert abs(fine-base['vector']['scattering_length_a0'])<2e-7
    base['controls']['density_and_outer_refinement']={'n_histogram_bins':1650,'n_laguerre_nodes':46,
        'outer_R_a0':R,'scattering_length_vector_a0':float(fine),
        'difference_from_baseline_a0':float(fine-base['vector']['scattering_length_a0']),
        'fold_exact_sample_error':src['fold_histogram_vs_exact_max_abs_error']}
    guidance={'negative_result':'No robust elastic-projection bound pole at signed source anchor. Short-distance log derivatives near resonance can instead give bound or virtual poles; they are not inferred from Stage V.',
       'what_is_missing':'Short-distance mutual polarization, rearrangement, multichannel coupling, retarded dipole tail, scalar source form factors inside overlap, excited-channel scattering, and capture are not solved. Bound excludes only the regular projected model; no rigorous five-body statement.',
       'model':'Frozen Coulomb fold using H(1s) and anchor-specific Stage V ABC density; leading nonretarded dipole C6 switched on only outside overlap and truncated in the negligible far vector tail; Yukawa tails switched on only outside overlap from physical derivatives.',
       'units':'a0=(m_e alpha_EM)^(-1) and energy m_e alpha_EM^2. Elastic sigma=4pi/(k^2+(k cot delta)^2).',
       'controls':'Scalar equations use x=m_phi_min R, avoiding unit-scale underresolution; benchmark spherical well tests both physical- and second-sheet shallow poles. ERE is fitted only on reported low-k window. A very large negative length on the long scalar length scale is not binding; its zero-energy cross section applies only to the extraordinarily low collision energies listed, never to ambient thermal matter.'}
    save(root/MIX/'low_energy_scattering.json',{'normalization_mu_over_me':MUS,'analytic_calibration':tests,'warnings':guidance,
        'cases':rows})
    save(root/MIX/'scalar_vector_binding.json',{'anchor':rows[0]['source'],'anchor_scalar':rows[0]['scalar'],
        'certification_scope':guidance,'cases':[{'candidate':r['source']['candidate'],'conditional_no_s_bound':r['candidate_conditional_no_s_bound_Bargmann'],
            'Bargmann':r['Bargmann_upper_contributions'],'poles':r['combined']['searched_poles'],
            'a_vector_a0':r['vector']['scattering_length_a0'],'a_scalar_a0':r['scalar_only']['scattering_length_a0'],
            'a_combined_a0':r['combined']['scattering_length_a0']} for r in rows]})
    plot(root/FIG,rows)


if __name__=='__main__':
    main()
