"""Stage III dipole response of neutral/charged scalar Coulomb clusters.

Run in repo root, OPENBLAS_NUM_THREADS=1:
    python -m experiments.gauge_comparison.stage3_response
Lengths are 1/(m0 alpha0), energies/frequencies m0 alpha0^2,
gauge weighted charges dimensionless. A fixed z component is enough for an
isotropic L=0 initial state. Every odd energy is a Ritz value, not a physical
resonance pole unless separately certified below the continuum.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from .stage2_response import _hydrogen
from .stage2_svm import CASES, CoulombCG, _templates, couplings, run_case

ROOT=Path(__file__).resolve().parents[2]
PROPERTY=Path("results/gauge_comparison/emergent_properties")
FIG=Path("results/gauge_comparison/figures")
FRAG=Path("results/gauge_comparison/few_body/fragmentation_thresholds.json")
DEFAULT_LADDER=(40,72,112)
DEFAULT_SEEDS=(329,)
FIT_TOL=2.e-10


class UnresolvedReference(Exception):
    """A requested L=0 reference is not separated even from odd Ritz states."""



def charged_dipole(species,mass_by_species,weighted):
    q=np.asarray(weighted)[list(species)]
    mass=np.asarray(mass_by_species)[list(species)]
    # In r_i-r_last, the CM subtraction shifts all coefficients.
    full=q-(mass/mass.sum())[:,None]*q.sum(axis=0)
    assert np.max(abs(full.sum(axis=0)))<1e-12
    return full[:-1]


def gauge_terms(label,eta):
    q=np.array([[2.,0.],[-1.,2.],[-1.,-2.]]) if label.startswith("II") else np.array([[2.],[-1.],[-1.]])
    wt=np.array([1.,eta])[:q.shape[1]]
    gram=(q*wt)@q.T
    scale=3./(-np.min(gram[np.triu_indices(3,1)]))
    Q=q*np.sqrt(scale*wt)
    v=couplings(label,eta)
    np.testing.assert_allclose(Q@Q.T,v,rtol=2e-14,atol=2e-14)
    return Q,v


def reflection(model):
    b=np.flatnonzero(np.array(model.species)==1)
    c=np.flatnonzero(np.array(model.species)==2)
    if len(b)!=len(c) or model.mass_species[1]!=model.mass_species[2]:
        return None
    order=np.arange(model.n)
    order[b],order[c]=c,b
    P=np.vstack((np.eye(model.n-1),np.zeros((1,model.n-1))))[order]
    R=P[:-1]-P[-1]
    np.testing.assert_allclose(R@R,np.eye(model.n-1))
    return R


def parity_group(model,parity):
    R=reflection(model)
    G=model.perm
    weights=np.ones(len(G))
    if R is not None and parity:
        G=np.concatenate([G,G@R],axis=0)
        weights=np.concatenate([weights,parity*weights])
    return G,weights/len(G)


def _scalar_model(species,masses,v):
    model=CoulombCG(species,masses,v)
    model.perm,_=parity_group(model,1)
    return model


def metric_solve(h,s,lowest=False):
    diag=s.diagonal()
    valid=diag>max(diag.max()*1.e-14,1.e-30)
    d=np.sqrt(diag[valid])
    h=h[np.ix_(valid,valid)]/d[:,None]/d[None,:]
    s=s[np.ix_(valid,valid)]/d[:,None]/d[None,:]
    w,u=eigh((s+s.T)*.5,check_finite=False)
    keep=w>FIT_TOL*w[-1]
    y=u[:,keep]/np.sqrt(w[keep])
    H=y.T@h@y
    E,U=eigh((H+H.T)*.5,subset_by_index=[0,0] if lowest else None,check_finite=False)
    V=np.zeros((len(valid),len(E)))
    V[valid]=(y@U)/d[:,None]
    return E,V,int(keep.sum())


def _covariance(a,b,ds,prep):
    P,bp,logdet_b,logdet_a=prep
    A=a[:,None,None]
    B=bp[None]
    total=A+B
    C=np.linalg.inv(total)
    ov=np.exp(1.5*(ds*(np.log(2)) + (logdet_a[:,None,None]+logdet_b[None,:,None])*.5
                   - np.linalg.slogdet(total)[1]))
    return A,B,C,ov


def odd_blocks(model,left,right,parity,*,dipole=None,coeff=None,tile=8):
    """Projected p-p S,H or scalar-to-p dipole source and exact D² closure.

    A p function is x_i,z exp(-sum x^T B x/2). In the transformed ket
    x'_j = P[j,k] x_k, so multiply each right polynomial index by P^T.
    Bra is unprojected: P_group is self-adjoint/idempotent, D has the
    selected reflection parity when the sectors are separately projected.
    """
    d=model.n-1
    P,w=parity_group(model,parity)
    Pt=P.transpose(0,2,1)
    logdet_a=np.linalg.slogdet(left)[1]
    logdet_b=np.linalg.slogdet(right)[1]
    Bp=Pt[None]@right[:,None]@P[None]
    if dipole is None:
        S=np.empty((len(left)*d,len(right)*d))
        H=np.empty_like(S)
        D2=None
    else:
        q=dipole.shape[1]
        f=np.zeros((len(right)*d,q))
        # D^2 is invariant only when computing diagonal closure or unprojected
        # channels. The reference uses the ground-even spatial projector.
        D2=np.zeros((q,q))
        Pg,wg=parity_group(model,1)
        assert len(left)<=len(right)
        Br=Pg.transpose(0,2,1)[None]@left[:,None]@Pg[None]
    G=model.g
    for i in range(0,len(left),tile):
        hi=min(len(left),i+tile)
        a=left[i:hi]
        A,B,C,ov=_covariance(a,right,d,(P,Bp,logdet_b,logdet_a[i:hi]))
        if dipole is not None:
            moment=(C@Pt[None,None])
            accum=np.einsum('a,abp,abpij,iQ,p->bjQ',coeff[i:hi],ov,moment,dipole,w,optimize=True)
            f+=accum.reshape(f.shape)
            del A,B,C,ov,moment
            _,_,Cov,W=_covariance(a,left,d,(Pg,Br,logdet_a,logdet_a[i:hi]))
            D2+=np.einsum('a,abp,abpij,iQ,jR,p,b->QR',coeff[i:hi],W,Cov,dipole,dipole,wg,coeff,optimize=True)
            continue
        X=A@G@B
        Tloc=3*np.trace(X@C,axis1=-2,axis2=-1)
        Tk=G-G@B@C-C@A@G+Tloc[...,None,None]*C+C@(X+X.swapaxes(-1,-2))@C
        var=np.einsum('pi,abgij,pj->abgp',model.terms,C,model.terms,optimize=True)
        vec=np.einsum('abgij,pj->abgpi',C,model.terms,optimize=True)
        coul=np.sqrt(2/(np.pi*var))*model.v
        V=C*np.sum(coul,axis=-1)[...,None,None]-np.einsum(
            'abgp,abgpi,abgpj->abgij',coul/(3*var),vec,vec,optimize=True)
        Sv=np.einsum('abg,abgij,g->abij',ov,C@Pt[None,None],w,optimize=True)
        Hv=np.einsum('abg,abgij,g->abij',ov,(Tk+V)@Pt[None,None],w,optimize=True)
        S[i*d:hi*d]=Sv.transpose(0,2,1,3).reshape((hi-i)*d,-1)
        H[i*d:hi*d]=Hv.transpose(0,2,1,3).reshape((hi-i)*d,-1)
    if dipole is not None:
        return f,D2
    asym=np.max(abs(H-H.T))/max(1.,np.max(abs(H)))
    assert asym<2e-9, asym
    return (S+S.T)*.5,(H+H.T)*.5,float(asym)


def _odd_pool(model,forms,seed):
    rng=np.random.default_rng(seed+5537)
    cuts=_templates(model)
    counts=len(forms)
    extra=[]
    params=[]
    for i in range((counts+1)//2):
        k=i%len(cuts)
        scale=.1*np.exp(rng.uniform(-2,2)) if i%3 else np.exp(rng.uniform(-1,1))
        template=cuts[k][1]
        extra.append(model.from_bonds(template*scale*np.exp(rng.uniform(-.5,.5,len(template)))))
        params.append(cuts[k][0])
    rows=[]
    count=[]
    for i,A in enumerate(forms):
        rows.append(A)
        if i%2==0:
            rows.append(extra[i//2])
        count.append(len(rows))
    return np.asarray(rows),count,params


def _sector_rows(model,ground,odd,indices,D,ladders,band,parity):
    Ss,Hs,_,_=ground.kernels(odd[indices],odd[indices])
    d=model.n-1
    Sp,Hp,asym=odd_blocks(model,odd,odd,parity)
    outputs=[]
    for j,k in ladders:
        E0,U,r0=metric_solve(Hs[:j,:j],Ss[:j,:j],True)
        basis=odd[:k]
        f,D2=odd_blocks(model,odd[indices][:j],basis,parity,dipole=D,coeff=U[:,0])
        E,X,r1=metric_solve(Hp[:k*d,:k*d],Sp[:k*d,:k*d])
        de=E-E0[0]
        if min(de)<=1.e-8:
            raise UnresolvedReference(float(E0[0]),float(E[0]),j,int(parity))
        dip=X.T@f
        alpha=2*(dip.T/de)@dip
        trk=2*(dip.T*de)@dip
        trk_ref=2*D.T@model.g@D
        d2_calc=dip.T@dip
        w=2*dip*dip*de[:,None]
        records=[]
        for j0,e in enumerate(E):
            status=('certified_bound_L1_sector' if e<band[0]-1e-7
                    else 'above_breakup_upper_pseudostate' if e>band[1]+1e-7
                    else 'threshold_undetermined_Ritz')
            records.append(dict(energy_upper=float(e),gap_Ritz=float(de[j0]),dipole_z=dip[j0].tolist(),
                                oscillator_weight=w[j0].tolist(),threshold_status=status))
        outputs.append(dict(ground_basis_size=j,odd_basis_size=k,L0_metric_rank=r0,L1_metric_rank=r1,
                            ground_energy_upper=float(E0[0]),alpha=alpha.tolist(),trk=trk.tolist(),
                            trk_exact=trk_ref.tolist(),trk_relative_error=float(np.linalg.norm(trk-trk_ref)/np.linalg.norm(trk_ref)),
                            closure_relative_error=float(np.linalg.norm(d2_calc-D2)/np.linalg.norm(D2)),
                            relative_hamiltonian_asymmetry=asym,records=records))
    return outputs


def threshold_band(label,species,fragments):
    entry=next(x for x in fragments['cases'] if x['candidate']==label)
    counts=[species.count(i) for i in range(3)]
    if counts==[2,2,2]:
        return entry['threshold_lower'],entry['threshold_upper']
    if sum(counts)==3:
        v=np.asarray(entry['v_species'])
        threshold=min([0.]+[-min(v[a,b],0.)**2/4 for a,b in itertools.combinations(species,2)])
        return threshold,threshold
    probe=next(f for f in entry['fragments'] if f['counts']==counts)
    return probe['breakup_threshold_lower'],probe['breakup_threshold_upper']


def response_case(label,eta,species,seed,requested,fragments):
    m=(1.,1.,1.)
    Q,V=gauge_terms(label,eta)
    model=CoulombCG(species,m,V)
    ground=_scalar_model(species,m,V)
    D=charged_dipole(species,m,Q)
    R=reflection(model)
    split=(R is not None and Q.shape[1]==2)
    if split:
        np.testing.assert_allclose(R.T@D,D*np.array([1,-1])[None,:],atol=1e-13)
    band=threshold_band(label,species,fragments)
    result=run_case(species,m,V,seed=seed,sizes=requested,trial_batch=28,
                    optimized_topologies=5,return_basis=True)
    forms=np.array(result['basis'])
    odd,counts,_=_odd_pool(model,forms,seed)
    ground_indices=np.asarray([0]+counts[:-1])
    # The first index of each iteration is previous total number of forms.
    assert np.allclose(odd[ground_indices],forms)
    sizes=[r['basis_size'] for r in result['basis_ladder']]
    ladder=[(j,counts[j-1]) for j in sizes]
    channel_sets=[([0],1),([1],-1)] if split else [(list(range(Q.shape[1])),1 if R is not None else 0)]
    out=[dict(ground_basis_size=j,odd_basis_size=k,blocks=[]) for j,k in ladder]
    for channels,p in channel_sets:
        blocks=_sector_rows(model,ground,odd,ground_indices,D[:,channels],ladder,band,p)
        for row,block in zip(out,blocks):
            row['blocks'].append(dict(channels=channels,parity=p,**block))
    for row in out:
        k=Q.shape[1]
        S=np.zeros((k,k)); T=np.zeros_like(S); T0=np.zeros_like(S)
        if split:
            assert abs(2*D[:,0].T@model.g@D[:,1])<1e-12
        for block in row['blocks']:
            idx=np.ix_(block['channels'],block['channels'])
            S[idx]=block['alpha']
            T[idx]=block['trk']
            T0[idx]=block['trk_exact']
        row['alpha_static']=S.tolist()
        row['alpha_eigenvalues']=np.linalg.eigvalsh(S).tolist()
        row['trk']=T.tolist(); row['trk_reference']=T0.tolist()
        row['trk_max_branch_relative_error']=max(x['trk_relative_error'] for x in row['blocks'])
        row['closure_max_branch_relative_error']=max(x['closure_relative_error'] for x in row['blocks'])
        row['ground_energy_upper']=row['blocks'][0]['ground_energy_upper']
        row['L1_overlap_rank']=sum(b['L1_metric_rank'] for b in row['blocks'])
        assert np.min(np.linalg.eigvalsh(S))>0
    active=[r for block in out[-1]['blocks'] for r in block['records']
            if max(r['oscillator_weight'])>1e-3]
    ground_charge=Q[list(species)].sum(axis=0)
    A,B=[np.array(x['alpha_static']) for x in out[-2:]]
    norm_change=float(np.linalg.norm(A-B)/np.linalg.norm(B))
    result=dict(candidate=label,eta=eta,species=list(species),composition=''.join("ABC"[i] for i in species),
                n=len(species),seed=seed,ground_basis_sizes=sizes,masses=m,
                weighted_gauge_charges=Q.tolist(),net_weighted_charge=ground_charge.tolist(),
                charge_operator_star=D.tolist(),exact_BC_reflection_split=split,
                threshold_lower=band[0],threshold_upper=band[1],
                ground_below_threshold_lower=bool(out[-1]['ground_energy_upper']<band[0]-1e-7),
                ground_below_threshold_upper=bool(out[-1]['ground_energy_upper']<band[1]-1e-7),
                ladder=out,static_refinement_fraction=norm_change,
                lowest_dipole_active_gap_Ritz=min(r['gap_Ritz'] for r in active) if active else None)
    return result


def _worker(args):
    t0=time.monotonic()
    try:
        case=response_case(*args)
    except UnresolvedReference as error:
        candidate,eta,species,seed,_,_=args
        e0,e1,j,parity=error.args
        print('UNRESOLVED REFERENCE',candidate,species,e0,e1,'basis',j,file=sys.stderr,flush=True)
        return dict(failed_attempt=True,candidate=candidate,eta=eta,species=list(species),n=len(species),
            composition=''.join("ABC"[i] for i in species),seed=seed,
            response_unverified='Odd Ritz energy is not separated above the even reference at this ladder rung. No susceptibility inferred.',
            reference_ground_energy_Ritz=e0,lowest_odd_energy_Ritz=e1,ground_basis_size=j,parity=parity)
    end=case['ladder'][-1]
    print(case['candidate'],case['composition'],end['ground_energy_upper'],end['alpha_eigenvalues'],
          'TRK',end['trk_max_branch_relative_error'],'dAlpha',case['static_refinement_fraction'],
          'wall',round(time.monotonic()-t0,1),file=sys.stderr,flush=True)
    return case


def _spectrum(row,nch):
    data=[]
    for b in row['blocks']:
        for r in b['records']:
            d=np.zeros(nch)
            d[b['channels']]=r['dipole_z']
            data.append((r['gap_Ritz'],d,r['threshold_status']))
    data.sort(key=lambda x:x[0])
    return np.asarray([z[0] for z in data]),np.asarray([z[1] for z in data]),[z[2] for z in data]


def susceptibility(row,frequencies,eta=0.,imaginary=False):
    nch=len(row['alpha_static'])
    e,d,_=_spectrum(row,nch)
    f=np.asarray(frequencies)
    den=e[:,None]**2 + f[None,:]**2 if imaginary else e[:,None]**2 - (f[None,:]+1j*eta)**2
    return np.einsum('ne,ni,nj->eij',2*e[:,None]/den,d,d,optimize=True)


def _compact_row(r):
    return {k:v for k,v in r.items() if k!='blocks'} | {
        'branches':[{k:v for k,v in b.items() if k!='records'} for b in r['blocks']]
    }


def _compact_case(r):
    return {k:v for k,v in r.items() if k!='ladder'}|{'ladder':[_compact_row(a) for a in r['ladder']]}


def _direct_hydrogen():
    H=np.array([[1,-1,0],[-1,1,0],[0,0,1.]])
    G=CoulombCG((0,1),(1,1,1),H)
    A=np.geomspace(1.e-4,4.e4,95).reshape(-1,1,1)
    r=_sector_rows(G,G,A,np.arange(len(A)),np.ones((1,1)),[(95,95)],(0,0),0)[0]
    e0=r['ground_energy_upper']; first=r['records'][0]['gap_Ritz']
    alpha=r['alpha'][0][0]; trk=r['trk'][0][0]
    exact=[-.25,3/16,36.,2.]
    actual=[e0,first,alpha,trk]
    np.testing.assert_allclose(actual,exact,rtol=2e-5)
    return dict(observables=['E0','first L1 gap','alpha_z','TRK_z'],actual=actual,exact=exact,
                closure_relative_error=r['closure_relative_error'])


def pulse(e,d,duration,omega,amp,dt):
    """Midpoint Strang propagation of a star Hamiltonian; D has only 0↔p entries."""
    nsteps=int(np.ceil(duration/dt))
    dt=duration/nsteps
    p=np.zeros(len(e),complex); a=1.+0j
    ph=np.exp(-.5j*dt*e)
    norm_d=np.linalg.norm(d); unit=d/norm_d
    Eold=0.; Pold=0.; work=0.
    max_pop=0.; max_norm_error=0.
    for i in range(nsteps):
        tm=(i+.5)*dt
        t=(i+1)*dt
        field=amp*np.sin(np.pi*tm/duration)**2*np.cos(omega*(tm-duration/2))
        p*=ph
        v=np.dot(unit,p)
        theta=field*dt*norm_d
        cos,si=np.cos(theta),1j*np.sin(theta)
        p+=(cos*v+si*a-v)*unit
        a=cos*a+si*v
        p*=ph
        Pop=np.abs(p)**2
        max_pop=max(max_pop,float(Pop.sum()))
        max_norm_error=max(max_norm_error,abs(Pop.sum()+abs(a)**2-1))
        Enew=amp*np.sin(np.pi*t/duration)**2*np.cos(omega*(t-duration/2))
        Pnew=2*np.real(a.conjugate()*np.dot(d,p))
        work -= (Enew-Eold)*.5*(Pold+Pnew)
        Eold=Enew; Pold=Pnew
    assert max_norm_error<1e-8
    return np.abs(p)**2,dict(dt=dt,nsteps=nsteps,pulse_amp=amp,max_excited_pop=max_pop,
                             final_ground_pop=float(abs(a)**2),norm_error=float(max_norm_error),
                             work=float(work),internal_energy=float(np.dot(e,np.abs(p)**2)))


def nonlinear_trial(case):
    top=case['ladder'][-1]
    e,d,status=_spectrum(top,len(top['alpha_static']))
    bonded=np.asarray([x=='certified_bound_L1_sector' for x in status])
    keep=e<max(20.,6*min(e))
    e,d,bonded=e[keep],d[keep],bonded[keep]
    ch=0
    eligible=np.where(bonded & (abs(d[:,ch])>1e-5))[0]
    if not len(eligible):
        return None
    target=int(eligible[np.argmax(d[eligible,ch]**2)])
    duration=80.
    chosen=e[target]
    out=[]
    for channel in range(d.shape[1]):
        for area_parameter in (.02,.08,.32,1.0,np.pi/2):
            # For matched resonant channel the RWA interaction area is
            # amp*d*T/4. Applied *physical field strength* is kept the
            # same when shifting to the other channel.
            amp=4*area_parameter/(abs(d[target,ch])*duration)
            prob,r=pulse(e,d[:,channel],duration,chosen,amp,.02)
            result=dict(channel=channel,pulse_area_reference_channel=area_parameter,**r)
            result.update(target_population=float(prob[target]),bound_population=float(prob[bonded].sum()),
                          bound_deposited_energy=float(prob[bonded]@e[bonded]),
                          pseudostate_population=float(prob[~bonded].sum()),
                          pseudostate_projected_energy=float(prob[~bonded]@e[~bonded]),
                          work_relative_error=abs(r['work']-r['internal_energy'])/max(1e-10,r['internal_energy']))
            if area_parameter in (.08,np.pi/2):
                pp,rr=pulse(e,d[:,channel],duration,chosen,amp,.01)
                result.update(dt_half_internal_energy=rr['internal_energy'],
                              dt_half_target_population=float(pp[target]),
                              dt_half_energy_relative_change=abs(rr['internal_energy']-r['internal_energy'])/max(1e-10,rr['internal_energy']))
            out.append(result)
    return dict(candidate=case['candidate'],composition=case['composition'],seed=case['seed'],duration=duration,
                target_frequency_Ritz=float(chosen),target_channel=ch,target_dipole=d[target].tolist(),
                retained_poles=len(e),cutoff=float(max(e)),runs=out,
                method='Finite smooth pulse in projected ground + L=1 Ritz space only. No L=2, other even states, fragmentation dynamics, or backreaction; high pulse strength is not a full-H result.')


def _write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def summarize(root,cases,fragments):
    failures=[c for c in cases if c.get('failed_attempt')]
    cases=[c for c in cases if not c.get('failed_attempt')]
    best={}
    for c in cases:
        key=(c['candidate'],tuple(c['species']))
        if key not in best or c['ladder'][-1]['ground_energy_upper'] < best[key]['ladder'][-1]['ground_energy_upper']:
            best[key]=c
    primary=list(best.values())
    trip={c['candidate']:c for c in primary if c['n']==3 and set(c['species'])=={0,1,2}}
    compact=[_compact_case(c) for c in cases]
    independent=[]
    res_norm=[]
    profiles=[]
    energy=[]
    for c in primary:
        if c['candidate'] not in trip:
            continue
        a=c['ladder'][-1]
        nch=len(a['alpha_static']); X=np.array(a['alpha_static'])
        for z in compact:
            if z['candidate']==c['candidate'] and z['species']==c['species'] and z['seed']==c['seed']:
                z['selected_for_figures_and_comparison']=True
        t=trip[c['candidate']]
        gap=t['threshold_lower']-t['ladder'][-1]['ground_energy_upper']
        assert gap>0
        exact=next(x for x in fragments['cases'] if x['candidate']==c['candidate'])
        v=np.array(exact['v_species'])
        attraction=-np.minimum(v[np.triu_indices(3,1)],0).sum()
        scale_total=6/attraction
        scale_bind=np.sqrt(1./gap)
        e,d,status=_spectrum(a,nch)
        osi=np.asarray([[2*x*y*y for y in z] for x,z in zip(e,d)])
        cert=np.array([r=='certified_bound_L1_sector' for r in status])
        pseudo=np.array([r=='above_breakup_upper_pseudostate' for r in status])
        meaningful=osi.max(axis=1)>1e-3
        if c['n']==6:
            tr=t['ladder'][-1]
            diag=np.diag(X); td=np.diag(tr['alpha_static'])
            denom=c['n']/3
            trust=c['ground_below_threshold_upper'] and c['static_refinement_fraction']<.10 and a['trk_max_branch_relative_error']<.10
            iw=np.array([0.,.2,.5,1.,2.])*gap
            aa=susceptibility(a,iw,imaginary=True); at=susceptibility(tr,iw,imaginary=True)
            ratios=np.diagonal(aa,axis1=1,axis2=2)/denom/np.diagonal(at,axis1=1,axis2=2)
            independent.append(dict(candidate=c['candidate'],static_R6=(diag/(denom*td)).tolist(),
                imaginary_frequency_omega_over_trimer_binding=(iw/gap).tolist(),imaginary_frequency_R6=ratios.tolist(),
                estimated_ground_below_fragmentation_upper=c['ground_below_threshold_upper'],
                certified_ground_below_all_fragmentation=c['ground_below_threshold_lower'],
                qualifies_as_provisional_numerical=(bool(trust)),
                physical_interpretation=('Numerical comparison of finite Ritz assemblies; not an experimentally or '
                    'mathematically established stable hexamer response.')))
        elif c['n']==3 and set(c['species'])=={0,1,2}:
            for i in np.flatnonzero(cert & meaningful):
                osc=osi[i]; part=np.linalg.norm(d[i])**2
                energy.append(dict(candidate=c['candidate'],composition=c['composition'],
                    gap_Ritz=float(e[i]),ritz_excited_stability_status=status[i],
                    gap_to_fragmentation_from_excited_Ritz_upper=float(c['threshold_lower']-(a['ground_energy_upper']+e[i])),
                    dipole_z=d[i].tolist(),oscillator_weight=osc.tolist(),
                    direct_to_ground_E1_rate_divided_by_m0_alpha0_power5=float(4/3*e[i]**3*part)))
        res_norm.append(dict(candidate=c['candidate'],composition=c['composition'],n=c['n'],seed=c['seed'],
             alpha_per_particle=(X/c['n']).tolist(),alpha_eig_per_particle=(np.linalg.eigvalsh(X)/c['n']).tolist(),
             alpha_equal_total_attraction=(X/scale_total**3).tolist(),
             alpha_equal_trimer_gap_1=(X/scale_bind**3).tolist(),pair_coefficient_scale_equal_total_attraction=float(scale_total),
             pair_coefficient_scale_equal_trimer_gap_1=float(scale_bind),trimer_gap_Ritz=gap,
             lowest_dipole_active_gap_equal_trimer_gap_1=(None if c['lowest_dipole_active_gap_Ritz'] is None else c['lowest_dipole_active_gap_Ritz']*scale_bind**2),
             bound_threshold_pole_counts=int(sum(cert)),
             oscillator_fraction_rigorous_below_threshold=(osi[cert].sum(axis=0)/osi.sum(axis=0)).tolist(),
             oscillator_fraction_above_upper_threshold=(osi[pseudo].sum(axis=0)/osi.sum(axis=0)).tolist(),
             oscillator_sum_by_channel=osi.sum(axis=0).tolist()))
        w=np.linspace(0,4*gap,281)
        damping=.045*gap
        chi=susceptibility(a,w,eta=damping)
        iw=np.linspace(0,4*gap,54)
        imag=susceptibility(a,iw,imaginary=True)
        refine=[]
        for prev in c['ladder'][:-1]:
            yy=susceptibility(prev,w,eta=damping)
            y0=susceptibility(prev,iw,imaginary=True)
            refine.append(dict(ground_basis_size=prev['ground_basis_size'],
                               complex_w_L2_discrepancy=float(np.linalg.norm(chi-yy)/np.linalg.norm(chi)),
                               imaginary_w_L2_discrepancy=float(np.linalg.norm(imag-y0)/np.linalg.norm(imag))))
        profiles.append(dict(candidate=c['candidate'],composition=c['composition'],n=c['n'],seed=c['seed'],
            omega=w.tolist(),sample_eta_for_visualization=damping,omega_ref_trimer_binding_Ritz=gap,
            chi_real=chi.real.tolist(),chi_imag=chi.imag.tolist(),
            imaginary_frequency=iw.tolist(),chi_at_imaginary_frequency=imag.tolist(),
            spectral_convergence_vs_final=refine,
            final_blocks=a['blocks']))
    checks={}
    for r in compact:
        key=r['candidate']+":"+r['composition']
        if key not in checks:
            checks[key]=[]
        checks[key].append(r)
    seed_tests=[]
    for group in checks.values():
        if len(group)>1:
            X,Y=[np.asarray(r['ladder'][-1]['alpha_static']) for r in group[:2]]
            seed_tests.append(dict(candidate=group[0]['candidate'],composition=group[0]['composition'],
                 seeds=[r['seed'] for r in group[:2]],fractional_alpha_difference=float(np.linalg.norm(X-Y)/max(np.linalg.norm(X),np.linalg.norm(Y)))))
    _write(root/PROPERTY/'static_response.json',dict(
        normalization='Dipole uses weighted gauge charges. Chi along one Cartesian axis; other two duplicate by rotational symmetry of L=0.',
        energy_matching='Coulomb g->s g with Q->sqrt(s) Q implies E->s^2 E and chi(0)->s^-3 chi(0).',
        coordinate_choice='CM acceleration removed even for net charged clusters.',
        symmetry='B,C interchange at equal masses implements even gauge channel 0 and odd gauge channel 1 when composition symmetric.',
        convergence_note='TRK is checked against each analytic channel. Local projected and weakly bound solutions require basis stability independent of TRK.',
        hydrogen_independent_analytic=_hydrogen(),hydrogen_general_matrix_benchmark=_direct_hydrogen(),
        numerical_seed_check=seed_tests,failed_reference_checks=failures,cases=compact,matched_comparisons=res_norm))
    _write(root/PROPERTY/'dynamic_response.json',dict(
        units='frequencies and energies m0 alpha0^2',convention='Retarded 2 Delta d d^T/[Delta^2-(omega+i eta)^2]. Eta is purely a displayed smoothing width, not a radiative or breakup lifetime.',
        threshold_rule='L1 Ritz below a rigorous fragmentation lower is a bound-sector existence certificate (modulo variational numerics); above fragmentation upper is a finite-basis pseudostate. In between is undetermined.',
        warning='Smooth response plots show basis-resolved strength; high-frequency peak structure is not a resolved true continuum or line identification.',cases=profiles))
    _write(root/PROPERTY/'collective_modes.json',dict(
        comparison='Matched gauge channel and same microscopic couplings, relative to two independent triangular trimers.',
        attribution='Nonadditivity in the projected few-body dipole response may suggest correlations. It does not alone identify a lifetime, a propagating collective mode, an extra gauge degree of freedom, or bulk material order.',
        rows=independent))
    non=None
    example=trip.get('II_rank2_eta_0.5')
    if example is not None:
        non=nonlinear_trial(example)
        if non:
            _write(root/PROPERTY/'nonlinear_response.json',non)
    if energy:
        _write(root/PROPERTY/'energy_storage.json',dict(
            interpretation='Weak dipole-addressed bound Ritz states are possible energy levels of this Coulomb model. The listed E1 coefficient is a conditional leading-order direct ground-state decay channel only; no absolute alpha0 is chosen, no total rate nor guaranteed useful extraction.',
            formula='For canonical V=alpha0 Q_i Q_j/r, Gamma_ground/(m0 alpha0^5)=(4/3) Delta^3 sum_a |d_a,z|^2 (single magnetic sublevel in an isotropic sample).',
            gaps_are_not_exact='Variational gaps are differences of Ritz values and are estimates, not certified interval endpoints.',
            rows=energy,projected_pulse_demonstration=non))
    return profiles,res_norm,independent,non


def plot(root,data):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/stage3-gauge-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    profiles,normal,ratios,non=data
    dest=root/FIG; dest.mkdir(exist_ok=True,parents=True)
    selected=sorted(ratios,key=lambda u:u['candidate'])
    if selected:
        fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        X=np.arange(len(selected))
        for channel,s in enumerate(('C0','C1')):
            ys=[r['static_R6'][channel] if len(r['static_R6'])>channel else np.nan for r in selected]
            ax[0].plot(X,ys,'o-',c=s,label=f'Channel {channel}')
        names=[r['candidate'].replace('_rank1_matched','').replace('_rank2_eta_',': ') for r in selected]
        ax[0].set_xticks(X,names);ax[0].axhline(1,c='.5',ls='--')
        ax[0].set(xlabel='Gauge candidate',ylabel='alpha(6) / [2 alpha(3)]',title='Static response: nonadditivity')
        ax[0].legend()
        for n in sorted(normal,key=lambda r:(r['candidate'],r['n'])):
            if n['n']!=3 or n['composition']!='ABC':continue
            y=np.diag(n['alpha_equal_trimer_gap_1'])
            ax[1].plot([0,1][:len(y)],y,'o-',label=n['candidate'].replace('_rank1_matched','').replace('_rank2_eta_',': '))
        ax[1].set_xticks([0,1]);ax[1].set(xlabel='Gauge channel',ylabel='Static alpha at equal trimer binding scale',title='Fairly scaled trimer response');ax[1].legend(fontsize=8)
        fig.savefig(dest/'stage3_static_collective_response.png',dpi=135);plt.close(fig)
    rows=sorted((z for z in profiles if z['n'] in (3,6) and z['composition'] in ('ABC','ABCABC')),key=lambda z:(z['candidate'],z['n']))
    if rows:
        names=sorted(set(z['candidate'] for z in rows))
        fig,axs=plt.subplots(len(names),2,figsize=(10,2.35*len(names)),layout='constrained',squeeze=False)
        for q,z in enumerate(rows):
            ax=axs[names.index(z['candidate']),int(z['n']==6)]
            w=np.asarray(z['omega'])/z['omega_ref_trimer_binding_Ritz']
            y=np.diagonal(np.asarray(z['chi_imag']),axis1=1,axis2=2)
            ax.plot(w,y);ax.set(xlabel='Frequency / trimer binding gap',ylabel='Im chi',
                    title=z['candidate']+'  '+z['composition'])
            for k in range(y.shape[1]):
                up=[r for block in z['final_blocks'] if k in block['channels'] for r in block['records']
                    if r['threshold_status']=='certified_bound_L1_sector' and max(r['oscillator_weight'])>.03]
                if up:
                    ax.plot([r['gap_Ritz']/z['omega_ref_trimer_binding_Ritz'] for r in up],
                            np.zeros(len(up)),'|',color=f'C{k}',ms=8)
        fig.savefig(dest/'stage3_dynamic_response.png',dpi=135);plt.close(fig)
    if non:
        fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
        for c in sorted(set(z['channel'] for z in non['runs'])):
            subset=[z for z in non['runs'] if z['channel']==c]
            ax.plot([z['pulse_area_reference_channel'] for z in subset],[z['target_population'] for z in subset],
                    'o-',label=f'Applied gauge channel {c}')
        ax.set(xlabel='Pulse area in reference channel',ylabel='Target projected population',title='Finite pulse in restricted Ritz space')
        ax.legend();fig.savefig(dest/'stage3_projected_pulse.png',dpi=135);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--ladder',nargs='+',type=int,default=DEFAULT_LADDER)
    p.add_argument('--seeds',nargs='+',type=int,default=DEFAULT_SEEDS)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--extra-composition',action='append',default=[],choices=('AB2','AB2C2'))
    p.add_argument('--extended',action='store_true',help='Use two neutral seeds and charged probes at eta=.5 and 1.')
    p.add_argument('--from-computed',nargs='+',type=Path,help='Reload source checkpoint JSONL actually produced by the same solver.')
    args=p.parse_args()
    fragments=json.loads((args.root/FRAG).read_text())
    if args.from_computed:
        rows=[json.loads(line) for p in args.from_computed for line in p.read_text().splitlines()]
    else:
        extra=tuple({'AB2':(0,1,1),'AB2C2':(0,1,1,2,2)}[s] for s in args.extra_composition)
        seeds=(329,1171) if args.extended else args.seeds
        jobs=[(label,eta,species,seed,tuple(args.ladder),fragments)
              for label,eta in CASES for species in ((0,1,2),(0,1,2,0,1,2),*extra) for seed in seeds]
        if args.extended:
            jobs+= [(label,eta,species,329,tuple(args.ladder),fragments)
                    for label,eta in (CASES[2],CASES[3]) for species in ((0,1,1),(0,1,1,2,2))
                    if species not in extra]
        if args.workers>1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                rows=list(ex.map(_worker,jobs))
        else:
            rows=list(map(_worker,jobs))
    rows.sort(key=lambda r:(r['candidate'],r['n'],r['composition'],r['seed']))
    data=summarize(args.root,rows,fragments)
    plot(args.root,data)


if __name__=='__main__':
    main()
