"""Stage V channel-resolved scalar source matrices in Coulomb Ritz states.

The scalar operators here are dH/dln Z_a = -V_a with fixed constituent mass,
with pair-only Coulomb interaction and no scalar self/radiative energy. All
energies and source derivatives have units m0 alpha0²; source conjugate to a
canonically normalized phi acquires d ln Z_a/dphi. Ritz numbers are not exact.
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
from scipy.optimize import linear_sum_assignment

from . import stage3_response as s3
from . import stage4_control as s4
from .stage2_svm import CoulombCG

ROOT=Path(__file__).resolve().parents[2]
PROPERTY=Path("results/gauge_comparison/emergent_properties")
OUTPUT=PROPERTY/"stage5_state_sources.json"
FIG=Path("results/gauge_comparison/figures")
MODELS=s4.CASES
LADDER=(48,80,120)
THRESHOLD_TOL=1e-7


def channel_matrices(basis,species,mass,charges):
    """Normalized projected Gaussian V by gauge channel and T, L=0 and L=1.

    Columns are weighted Q_a. Same-species symmetrization is not needed for
    ABC; this function intentionally checks the three distinguishable particles.
    """
    if tuple(species)!=(0,1,2):
        raise ValueError("This kernel is validated for one particle per species, ABC.")
    d=len(species)-1
    N=len(basis)
    Q=np.asarray(charges)
    m=CoulombCG(species,mass,Q@Q.T)
    nchan=Q.shape[1]
    Va=np.asarray([Q[i]*Q[j] for i,j in m.pairs])
    det=np.linalg.slogdet(basis)[1]
    ss=np.empty((N,N)); sp=np.empty((N*d,N*d))
    TS=np.empty_like(ss); TP=np.empty_like(sp)
    VS=np.empty((nchan,N,N)); VP=np.empty((nchan,N*d,N*d))
    dcoef=s3.charged_dipole(species,mass,Q)
    DS=np.empty((N,N*d,nchan))
    for ix in range(0,N,12):
        stop=min(ix+12,N)
        A=basis[ix:stop,None]
        B=basis[None]
        C=np.linalg.inv(A+B)
        ov=np.exp(1.5*(d*np.log(2)+(det[ix:stop,None]+det[None,:])*.5+
                       np.linalg.slogdet(C)[1]))
        var=np.einsum('pi,abij,pj->abp',m.terms,C,m.terms,optimize=True)
        cl=np.einsum('abij,pj->abpi',C,m.terms,optimize=True)
        vv=np.sqrt(2/(np.pi*var))[...,None]*Va
        s=ov
        ss[ix:stop]=s
        TS[ix:stop]=3*np.trace(A@m.g@B@C,axis1=-2,axis2=-1)*ov
        VS[:,ix:stop]=np.moveaxis(ov[...,None]*vv.sum(axis=-2),-1,0)
        cov=C
        X=A@m.g@B
        Tloc=3*np.trace(X@C,axis1=-2,axis2=-1)
        Tk=m.g-m.g@B@C-C@A@m.g+Tloc[...,None,None]*C+C@(X+X.swapaxes(-1,-2))@C
        Vk=C[...,None,:,:]*vv.sum(axis=-2)[..., :,None,None]-np.einsum(
            'abpc,abpi,abpj->abcij',vv/(3*var[...,None]),cl,cl,optimize=True)
        pack=lambda T:T.transpose(0,2,1,3).reshape((stop-ix)*d,N*d)
        sp[ix*d:stop*d]=pack(ov[...,None,None]*cov)
        TP[ix*d:stop*d]=pack(ov[...,None,None]*Tk)
        for ch in range(nchan):
            VP[ch,ix*d:stop*d]=pack(ov[...,None,None]*Vk[:,:,ch])
        DS[ix:stop]=(ov[...,None,None]*(C@dcoef)).reshape(stop-ix,N*d,nchan)
    sy=lambda A:(A+A.swapaxes(-1,-2))/2
    assert max(np.max(abs(TP-TP.T))/max(1.,np.max(abs(TP))),
               np.max(abs(VP-VP.swapaxes(-1,-2)))/max(1.,np.max(abs(VP))))<1e-8
    return sy(ss),sy(sp),sy(TS),sy(TP),sy(VS),sy(VP),DS


def phasing(E0,Es,Up,Dz,threshold,nchan,allow_coarse=False):
    z=Dz[0]
    bright=[]
    for a in range(nchan):
        m=np.flatnonzero((Es<threshold-THRESHOLD_TOL)&(abs(z[:,a])>.25))
        if not len(m) and allow_coarse:
            m=np.flatnonzero(abs(z[:,a])>.25)
        if not len(m):
            raise ValueError("no resolvable bright bound pole")
        bright.append(int(m[0]))
    if len(set(bright))!=nchan:
        raise ArithmeticError("same numerical pole selected twice")
    other=[int(i) for i,g in enumerate(Es) if g<threshold-THRESHOLD_TOL and
           i not in bright and (Es[i]-E0)>0]
    selected=bright+other
    sign=[]
    for k,j in enumerate(selected):
        a=k if k<nchan else int(np.argmax(abs(z[j])))
        sign.append(1 if z[j,a]>=0 else -1)
    sign=np.array(sign)
    return bright,other,selected,sign


def data_stages(basis,mass,Q,certify=True):
    s,p,ts,tp,vs,vp,db=channel_matrices(basis,(0,1,2),mass,Q)
    Hs=ts+vs.sum(axis=0)
    Hp=tp+vp.sum(axis=0)
    Eg,Ug,rs=s3.metric_solve(Hs,s,True)
    E,Up,rp=s3.metric_solve(Hp,p)
    d=np.einsum('i,ijc,jk->kc',Ug[:,0],db,Up,optimize=True)[None]
    th=s4.threshold(mass,Q@Q.T)
    n=Q.shape[1]
    bright,other,idx,sign=phasing(Eg[0],E,Up,d,th,n,allow_coarse=not certify)
    sec=Up[:,idx]*sign
    gs=Ug[:,0]
    state_labels=['g']+[f'e{a}' for a in range(n)]+[f'p_extra_{i}' for i in range(len(other))]
    energies=np.concatenate([Eg,E[idx]])
    S=np.zeros((n,len(energies),len(energies)))
    V=S.copy()
    V[:,0,0]=np.einsum('i,aij,j->a',gs,vs,gs,optimize=True)
    V[:,1:,1:]=np.einsum('ia,pij,jb->pab',sec,vp,sec,optimize=True)
    V=(V+V.swapaxes(-1,-2))*.5
    dip=S.copy()
    dip[:,0,1:]=(sign[:,None]*d[0,idx]).T
    dip[:,1:,0]=dip[:,0,1:]
    K=np.concatenate([[gs@ts@gs],np.einsum('ia,ij,ja->a',sec,tp,sec,optimize=True)])
    Vdiag=np.diagonal(V,axis1=1,axis2=2).T
    assert np.max(abs(K+Vdiag.sum(axis=1)-energies))<2e-6
    return dict(basis=basis,full_odd_coeff=Up,ground_coeff=gs,odd_coeff=sec,odd_energies=E,odd_d=d,
                s=s,p=p,ts=ts,tp=tp,vs=vs,vp=vp,kinetic=K,energies=energies,V=V,frac_ground_metric_rank=rs,
                frac_odd_metric_rank=rp,selected_indices=idx,threshold=th,labels=state_labels,dip=dip,
                gauge_bright_indices=bright,relative_virial=np.abs(2*K+Vdiag.sum(axis=1))/np.maximum(abs(energies),1e-12))


def _within(b,log_z,m):
    return b['ts']+np.einsum('a,aij->ij',np.exp(-log_z),b['vs']), b['tp']+np.einsum('a,aij->ij',np.exp(-log_z),b['vp'])


def perturb_verify(b,log_z,steps):
    Hs,Hp=_within(b,log_z,None)
    lam0,U0,_=s3.metric_solve(Hs,b['s'],True)
    lam1,U1,_=s3.metric_solve(Hp,b['p'])
    if steps:
        scores=abs(b['odd_coeff'].T@b['p']@U1)**2
        i,r=linear_sum_assignment(-scores)
        assert np.array_equal(i,np.arange(len(i)))
        return np.concatenate([lam0,lam1[r]]),np.concatenate([[abs(b['ground_coeff']@b['s']@U0[:,0])**2],scores[i,r]])
    return lam0,lam1


def verify(b,Q,mass,epsilons=(.001,.0003)):
    n=Q.shape[1]
    comp=[]
    analytic=-np.diagonal(b['V'],axis1=1,axis2=2).T
    for eps in epsilons:
        vals=[];overlap=[]
        for a in range(n):
            evec=np.eye(n)[a]*eps
            Eplus,ovplus=perturb_verify(b,evec,True)
            Eminus,ovminus=perturb_verify(b,-evec,True)
            vals.append((Eplus-Eminus)/(2*eps))
            overlap.append(float(min(ovplus.min(),ovminus.min())))
        dr=np.stack(vals,axis=-1)
        comp.append(dict(log_Z_step=eps,derivative_by_state=dr.tolist(),
                         max_absolute_difference=float(np.max(abs(dr-analytic))),
                         max_scaled_difference=float(np.max(abs(dr-analytic)/np.maximum(1,abs(analytic)))),
                         minimum_same_state_overlap=min(overlap)))
    # For simultaneous Coulomb scaling s, exact dilation maps A→s²A and
    # Q→sqrt(s) Q. Test all selected Ritz levels in the scaled basis.
    scale=1.13
    U,V,C,D,W,X,_=channel_matrices(b['basis']*scale**2,(0,1,2),mass,Q*np.sqrt(scale))
    e0=float(b['ground_coeff']@(C+W.sum(axis=0))@b['ground_coeff'])
    ep=np.einsum('ia,ij,ja->a',b['odd_coeff']*scale,D+X.sum(axis=0),b['odd_coeff']*scale,optimize=True)
    energies=np.concatenate([[e0],ep])
    assert np.max(abs(energies-scale**2*b['energies']))<5e-7
    return dict(independent_ln_Z_central_difference=comp,
                scaled_spatial_forms_energy=energies.tolist(),
                expected_scaled_energy=(scale**2*b['energies']).tolist(),
                exact_global_scale_multiplier=scale,
                max_absolute_energy_scaling_error=float(np.max(abs(energies-scale**2*b['energies']))))


def pack(b,Q,mass):
    n=Q.shape[1]
    k=min(len(b['energies']),n+1)
    sdiag=-np.diagonal(b['V'],axis1=1,axis2=2).T
    e=b['energies']
    rows=[]
    nbody=len(mass)
    for j,(label,energy,T,S) in enumerate(zip(b['labels'],e,b['kinetic'],sdiag)):
        row=dict(label=label,energy=float(energy),kinetic=float(T),delta_E_from_ground=float(energy-e[0]),
                 source_vector=S.tolist(),source_per_particle=(S/nbody).tolist(),
                 source_per_bare_mass_in_alpha0_squared=(S/sum(mass)).tolist(),
                 source_per_absolute_internal_energy=(S/abs(energy)).tolist(),
                 channel_fraction_of_signed_sum=(S/np.sum(S)).tolist(),
                 virial_relative=float(b['relative_virial'][j]),
                 state_below_exact_breakup=bool(energy<b['threshold']-THRESHOLD_TOL),
                 estimated_gap_to_fragmentation=float(b['threshold']-energy),
                 delta_source_from_ground=(S-sdiag[0]).tolist(),
                 source_difference_per_input_gap=((S-sdiag[0])/(energy-e[0])).tolist() if j else None)
        rows.append(row)
    delta=sdiag[1:k]-sdiag[0]
    vals=np.linalg.svd(delta,compute_uv=False)
    return dict(state_labels=b['labels'],energies=b['energies'].tolist(),states=rows,
                scalar_source_matrices=(-b['V']).tolist(),gauge_z_dipole_matrices=b['dip'].tolist(),
                kinetic_expectation=b['kinetic'].tolist(),threshold=float(b['threshold']),
                rank0=b['frac_ground_metric_rank'],rank1=b['frac_odd_metric_rank'],
                bright_source_difference_matrix=delta.tolist(),bright_source_singular_values=vals.tolist(),
                bright_source_condition_number=float(vals[0]/vals[-1]) if vals[-1]>1e-12 else None,
                three_level=dict(state_labels=b['labels'][:k],energies=b['energies'][:k].tolist(),
                             gauge_z_dipole_matrices=b['dip'][:,:k,:k].tolist(),
                             scalar_source_matrices=(-b['V'][:,:k,:k]).tolist(),
                             potential_channel_matrices=b['V'][:,:k,:k].tolist(),
                             state_below_exact_breakup=[bool(x<b['threshold']-THRESHOLD_TOL) for x in e[:k]],
                             threshold=float(b['threshold'])))


def make_case(args):
    label,eta,mass,seed,ladder=args
    t0=time.monotonic()
    Q,V=s3.gauge_terms(label,eta)
    forms=s4.basis_bank(label,eta,ladder[-1],seed)
    rows=[]
    for n in ladder:
        b=data_stages(forms[:2*n],mass,Q,certify=n==ladder[-1])
        r=pack(b,Q,mass)
        r['form_pairs']=n
        rows.append(r)
    rep=verify(b,Q,mass)
    if rep['independent_ln_Z_central_difference'][-1]['max_scaled_difference']>3e-4:
        raise AssertionError(rep)
    c=rows[-1]
    print(label,mass,seed, c['three_level']['energies'],c['bright_source_singular_values'],
          'virial max',max(x['virial_relative'] for x in c['states']),
          'wall',time.monotonic()-t0, file=sys.stderr,flush=True)
    return dict(candidate=label,eta=eta,mass_by_species=mass,seed=seed,
                potential_parameters=dict(weighted_gauge_charges=Q.tolist(),pair_potential_matrix=V.tolist()),
                threshold=c['threshold'],basis_ladder=rows,verification=rep,**{
                  k:v for k,v in c.items() if k not in ('form_pairs','threshold')})


def write_main(root,rr):
    s3._write(root/OUTPUT,dict(
        convention="Fixed bare masses and diagonal Z_a with Z_a(phi0)=1. Source_a=dH/dln Z_a=-V_a; scalar field equation in (+,-,-,-) has RHS minus summed canonical scalar source. Gauge z dipole uses weighted charges, D=Q(r−R_CM). Internal energies, including unshifted ground and excited energies, and source matrices are in m0 alpha0^2.",
        absent_terms=["bare mass scalar derivative","self-field renormalization and short-distance structure","radiative and scalar-mediated corrections","EFT matching data and any resulting mass loop counterterms"],
        matrix_selection_rules="Uniform scalar is rotational scalar and parity-even so ground-to-p blocks are exact zero; equal B,C masses add reflection parity, opposite bright lines then do not couple to either diagonal Z source. Rank and accessibility apply to the truncated operator space only.",
        common_scaling="If all V_a coefficients multiplied by s, H mapped by dilation has E→s² E, so ∑_a S_a=-2E at exact eigenstates (verified up to variational virial errors).",
        stability_rule="L=1 energies below exact ABC dimer breakup in relevant run establish an L1 bound state even though gaps are differences of approximate Ritz estimates.",
        population_hull="With negligible source coherences, population mixing traces convex hull of the reported source vectors; exact equal-mass bright three-level uniform source operators are diagonal. One scalar coupling vector projects to one real output, regardless of channel-space rank.",
        cases=rr))



def reflection_operator(basis):
    """Canonical map of reflection-closure partners for 2-vector star basis."""
    d=2; N=len(basis)
    m=CoulombCG((0,1,2),(1.,1.,1.),np.eye(3))
    R=s3.reflection(m)
    M=np.zeros((N*d,N*d))
    for n in range(N):
        p=n^1
        assert np.allclose(basis[p],R.T@basis[n]@R,atol=1e-9,rtol=1e-9)
        M[p*d:(p+1)*d,n*d:(n+1)*d]=R.T
    return M


def parity_compare(eta,basis):
    Q,_=s3.gauge_terms('II_near_crossing',eta)
    mas=(1.,1.,1.)
    ss,sp,T0,T1,V0,V1,db=channel_matrices(basis,(0,1,2),mas,Q)
    e0,U0,_=s3.metric_solve(T0+V0.sum(axis=0),ss,True)
    hp=T1+V1.sum(axis=0)
    M=reflection_operator(basis)
    S=[]
    for a, parity in enumerate((1,-1)):
        P=(np.eye(len(M))+parity*M)*.5
        ep, u, rank=s3.metric_solve(P.T@hp@P,P.T@sp@P)
        C=P@u
        Dip=np.einsum('i,ijc,jk->kc',U0[:,0],db,C,optimize=True)
        active=np.flatnonzero((ep<s4.threshold(mas,Q@Q.T)-1e-7)&(abs(Dip[:,a])>.25))
        if len(active)==0:
            raise ValueError(('no bright line',eta,parity))
        choose=int(active[0])
        vector=C[:,choose]
        pot=np.einsum('i,aij,j->a',vector,V1,vector,optimize=True)
        kinetic=vector@T1@vector
        S.append(dict(channel=a,reflection_parity=parity,energy=float(ep[choose]),
                      gap_Ritz=float(ep[choose]-e0[0]),
                      dipole_z=Dip[choose].tolist(),source_vector=(-pot).tolist(),
                      ground_energy=float(e0[0]),metric_rank=rank,
                      virial_relative=float(abs(2*kinetic+pot.sum())/abs(ep[choose]))))
    return S[0],S[1]


def energy_crossing_sweep(ladder):
    from scipy.optimize import brentq
    results=[]
    for seed,count in ((329,ladder[-2]),(329,ladder[-1]),(1171,ladder[-1])):
        # Same bank and same numerical cut for all eta to avoid pseudo-crossing
        # from moving basis quality; symmetry diagonalization forbids mixing.
        b=s4.basis_bank('II_near_crossing',.74,ladder[-1],seed)[:2*count]
        def return_diff(eta):
            a,c=parity_compare(eta,b)
            return a['energy']-c['energy']
        e0,e1=map(return_diff,(.5,1.))
        eta=brentq(return_diff,.5,1.,xtol=2e-7)
        a,c=parity_compare(eta,b)
        d=np.asarray(a['source_vector'])-c['source_vector']
        results.append(dict(form_pairs=count,seed=seed,numerical_crossing_eta=float(eta),
                            endpoint_splittings=[e0,e1],lines=[a,c],energy_splitting_Ritz=a['energy']-c['energy'],
                            channel_source_difference=d.tolist(),signed_total_source_diff=float(sum(d)),
                            magnitude_channel_source_difference=float(np.linalg.norm(d))))
    return results


def cross_density_slope(b,Q,mass):
    """Odd source coefficient F_gp(k)=i*k*A+O(k|k|), pair-only, q fixed.

    For fixed particle positions the cross E_i·E_j source is invariant under
    reflection about the pair midpoint. Its dressing at k=0 is V_ij. The sole
    leading odd factor is the midpoint phase, giving moment r_mid,z V_ij.
    """
    A=b['basis']
    m=CoulombCG((0,1,2),mass,Q@Q.T)
    coords=np.vstack([np.eye(2),np.zeros((1,2))])
    coords-=np.average(coords,axis=0,weights=mass)
    d=2;N=len(A);cg=b['ground_coeff'];cp=b['odd_coeff'][:,:Q.shape[1]]
    slope=np.zeros((Q.shape[1],len(cp.T)))
    logdet=np.linalg.slogdet(A)[1]
    for i in range(0,N,16):
        j=min(i+16,N)
        C=np.linalg.inv(A[i:j,None]+A[None])
        ov=np.exp(1.5*(d*np.log(2)+(logdet[i:j,None]+logdet[None,:])*.5+
                       np.linalg.slogdet(C)[1]))
        for ix,(a,c) in enumerate(m.pairs):
            u=C@m.terms[ix]
            var=u@m.terms[ix]
            h=.5*(coords[a]+coords[c])
            t=C@h
            # Gaussian moment rho-weight E[x_p,z x_h,z/r] =
            # sqrt(2/(pi v)) * (C h - (C l)(l^T C h)/(3v)).
            ren=(t-u*((u@h)/(3*var))[...,None])*np.sqrt(2/(np.pi*var))[...,None]
            k=np.einsum('i,ij,ijd->jd',cg[i:j],ov,ren,optimize=True).ravel()@cp
            slope -= np.outer(Q[a]*Q[c],k)
    return slope


def finite_q_ground_odd(b,Q,mass,kz,radial_nodes=16,angular_nodes=12):
    """Fourier transform of cross electric energy for the ground/bright block.

    For positive k=|kz|, use
    I_ij(kz)=(exp(i kz z_i)+exp(i kz z_j))/(2 r_ij)
            -(k/4) int_0^pi exp(i kz z_R - k r_ij sin(theta)/2) dtheta.
    R is the point t r_i+(1-t)r_j with t=(1+cos(theta))/2.
    Formula follows by integration by parts plus Feynman parameterization of
    the product of point Coulomb potentials. The scalar-source sign is -I_ij.
    Only finite pair terms, not divergent constituent self-fields, are kept.
    """
    from scipy.special import roots_genlaguerre,spherical_jn
    from numpy.polynomial.legendre import leggauss
    A=b['basis']
    m=CoulombCG((0,1,2),mass,Q@Q.T)
    coords=np.vstack([np.eye(2),np.zeros((1,2))])
    coords-=np.average(coords,axis=0,weights=mass)
    d=2;N=len(A);cg=b['ground_coeff'];cp=b['odd_coeff'][:,:Q.shape[1]]
    ground=np.zeros(Q.shape[1]); gp=np.zeros((Q.shape[1],cp.shape[1]))
    logdet=np.linalg.slogdet(A)[1]
    X0,W0=roots_genlaguerre(radial_nodes,0.0)
    X1,W1=roots_genlaguerre(radial_nodes,0.5)
    gamma=np.sqrt(np.pi)/2
    st,sw=leggauss(angular_nodes)
    angles=(st+1)*np.pi/2
    sin,cos=np.sin(angles),np.cos(angles)
    abs_k=abs(kz)

    def kernel(cov,u,var,h,shape,extra,inv):
        t=cov@h
        w=u@h
        preserve=w/var
        c=t-u*preserve[...,None]
        variance=t@h-w*w/var
        rho=np.sqrt(var[...,None]*2*shape)
        z=kz*preserve[...,None]*rho
        j0=np.sinc(z/np.pi)
        j1=spherical_jn(1,abs(z))*np.sign(z)
        freq=np.exp(-.5*kz*kz*variance)
        term0=np.sum(j0*extra,axis=-1)
        term1=np.sum(rho*j1*extra,axis=-1)
        if inv:
            freq/=np.sqrt(2*var)
        return freq*term0,freq[...,None]*(u*(term1/var)[...,None]+kz*c*term0[...,None])

    for i in range(0,N,12):
        j=min(i+12,N)
        C=np.linalg.inv(A[i:j,None]+A[None])
        ov=np.exp(1.5*(d*np.log(2)+(logdet[i:j,None]+logdet[None,:])*.5+
                       np.linalg.slogdet(C)[1]))
        for ix,(a,c) in enumerate(m.pairs):
            u=C@m.terms[ix]
            var=u@m.terms[ix]
            g=np.zeros_like(var)
            v=np.zeros_like(u)
            for h in (coords[a],coords[c]):
                y,z=kernel(C,u,var,h,X0,W0/gamma,True)
                g+=.5*y;v+=.5*z
            rad=np.sqrt(2*var[...,None]*X1)
            if abs_k>0:
                for si,co,wei in zip(sin,cos,sw):
                    h=(coords[a]+coords[c])*.5+(coords[a]-coords[c])*.5*co
                    ex=np.exp(-abs_k*.5*si*rad)*W1/gamma
                    y,z=kernel(C,u,var,h,X1,ex,False)
                    weight=abs_k*np.pi/8*wei
                    g-=weight*y;v-=weight*z
            k0=np.einsum('i,ij,ij,j->',cg[i:j],ov,g,cg,optimize=True)
            k1=np.einsum('i,ij,ijd->jd',cg[i:j],ov,v,optimize=True).ravel()@cp
            ground-=Q[a]*Q[c]*k0;gp-=np.outer(Q[a]*Q[c],k1)
    return ground,gp


def finite_q_emit():
    result=[]
    label,eta=MODELS[1]
    Q,_=s3.gauge_terms(label,eta)
    mass=(1.,1.,1.)
    ba=s4.basis_bank(label,eta,80,329)
    for size in (48,80):
        b=data_stages(ba[:2*size],mass,Q)
        slopes=cross_density_slope(b,Q,mass)
        qs=[]
        for wave in (0.,.02,.10,.25,.5):
            start=time.monotonic()
            r,p=finite_q_ground_odd(b,Q,mass,wave)
            if wave==0:
                np.testing.assert_allclose(r,-b['V'][:,0,0],rtol=1e-7,atol=1e-9)
                assert np.max(abs(p))<1e-10
            qs.append(dict(k_z=wave,scalar_ground_form_factor_real=r.tolist(),ground_to_bright_imaginary=p.tolist(),
                           ground_to_bright_real=np.zeros_like(p).tolist(),coefficient_from_k=(p/wave).tolist() if wave else None))
            print('finite-k',size,wave,round(time.monotonic()-start,2),'s',file=sys.stderr,flush=True)
        ref,qref=finite_q_ground_odd(b,Q,mass,.25,radial_nodes=28,angular_nodes=20)
        comp=dict(k=.25,ground_max_abs_quadrature_difference=float(np.max(abs(ref-qs[3]['scalar_ground_form_factor_real']))),
                  transition_max_abs_quadrature_difference=float(np.max(abs(qref-qs[3]['ground_to_bright_imaginary']))))
        result.append(dict(form_pairs=size,first_order_coefficient=slopes.tolist(),data=qs,quadrature_refinement=comp))
    return dict(candidate=label,eta=eta,masses=mass,coordinates="k_z units m0 alpha0",
                scope="Pair-only cross electrostatic source with fixed constituent masses. Point self-energy counterterms, radiative corrections and on-shell emission excluded.",
                formula="(e^{ik z_i}+e^{ik z_j})/(2r_ij) - |k|/4 integral_0^pi exp(ik z_t - |k| r_ij sin(theta)/2) dtheta; scalar sign and weighted charges applied in sums.",
                selection_rule="Even ground-state response is real; ground to odd is purely imaginary and vanishes at k=0, with odd linear coefficient computed independently. Reflection selection between B/C branches still holds at equal masses.",
                samples=result)



def plot(root,d):
    os.environ.setdefault('XDG_CACHE_HOME','/tmp/stage5-xdg')
    os.environ.setdefault('MPLCONFIGDIR','/tmp/stage5-gauge-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=root/FIG;out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for c in d['cases']:
        if c['seed']!=329 or c['mass_by_species']!=[1.,1.,1.] or c['candidate'].startswith('I_'):
            continue
        z=np.array([r['source_vector'] for r in c['states'][:3]])
        cyc=z[[0,1,2,0]]
        axes[0].fill(cyc[:,0],cyc[:,1],alpha=.12)
        axes[0].plot(cyc[:,0],cyc[:,1],'o-',label='eta='+str(c['eta']))
        for a,key in zip(z,('g','e0','e1')):
            axes[0].annotate(key,a,xytext=(5,5),textcoords='offset points')
    axes[0].set(xlabel='S0 (m0 alpha0^2)',ylabel='S1 (m0 alpha0^2)',title='Uniform source population hull')
    axes[0].legend()
    for q in d['finite_wavenumber_pair_source']['samples'][-1:]:
        w=[a['k_z'] for a in q['data']]
        a=np.array([r['ground_to_bright_imaginary'] for r in q['data']])
        for c in (0,1):
            axes[1].plot(w,a[:,c,0],'o-',label=f'S{c} -> e0')
            axes[1].plot(w,a[:,c,1],'x--',label=f'S{c} -> e1')
    axes[1].set(xlabel='k_z (m0 alpha0)',ylabel='Imaginary pair source',title='Finite-k ground-to-odd coupling')
    axes[1].legend(fontsize=8)
    fig.savefig(out/'stage5_scalar_source_response.png',dpi=145)
    plt.close(fig)


def supplement(root):
    path=root/OUTPUT
    d=json.loads(path.read_text())
    n=tuple(r['form_pairs'] for r in d['cases'][0]['basis_ladder'])
    d['near_degeneracy_same_energy_control']=energy_crossing_sweep(n)
    # Check that exact symmetry protects only unlike B/C parity, not both odd
    # components after species masses differ. A single scalar contraction
    # can produce a real time-dependent cross term even without populations changing.
    beats=[]
    for case in d['cases']:
        b=case['three_level']
        if len(b['state_labels'])!=3:
            continue
        s=np.asarray(b['scalar_source_matrices'])
        phase=np.linspace(0,2*np.pi,9)
        average=.5*(s[:,1,1]+s[:,2,2])
        x=s[:,1,2]
        beats.append(dict(candidate=case['candidate'],mass_by_species=case['mass_by_species'],seed=case['seed'],
                          bright_superposition='(|e0>+|e1>)/sqrt(2), no applied fields during free evolution',
                          relative_phase_samples=phase.tolist(),source_samples=(average[:,None]+x[:,None]*np.cos(phase)).T.tolist(),
                          beat_omega_Ritz=abs(b['energies'][1]-b['energies'][2]),per_channel_modulation_amplitude=abs(x).tolist(),
                          coherent_source_amplitude_for_g_e_pair_uniform=0.))
    d['coherent_uniform_source_examples']=beats
    t0=time.monotonic()
    d['finite_wavenumber_pair_source']=finite_q_emit()
    print('finite-k completed',time.monotonic()-t0,file=sys.stderr,flush=True)
    s3._write(path,d)
    plot(root,d)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--ladder',type=int,nargs='+',default=LADDER)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--core-only',action='store_true',help='Skip supplemental mass asymmetry and second seed probes.')
    parser.add_argument('--output-secondary',action='store_true',help='Append supplemental analyses to the main JSON.')
    arg=parser.parse_args()
    if arg.output_secondary:
        supplement(arg.root)
        return
    jobs=[(label,eta,(1.,1.,1.),329,arg.ladder) for label,eta in MODELS]
    if not arg.core_only:
        jobs.extend((label,eta,m,seed,arg.ladder) for label,eta in MODELS[1:]
                    for m,seed in (((1.,1.,1.),1171),((1.,.9,1.1),329)))
    if arg.workers>1:
        with ProcessPoolExecutor(max_workers=arg.workers) as ex:
            rr=list(ex.map(make_case,jobs))
    else:
        rr=list(map(make_case,jobs))
    write_main(arg.root,rr)
    if not arg.core_only:
        supplement(arg.root)


if __name__=='__main__':
    main()
