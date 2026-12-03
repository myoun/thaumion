"""Stage IV conditional time-domain control and broken-symmetry dipoles.

Isotropic NR Coulomb scalar model, time in 1/(m0 alpha0^2), energies/frequencies
in m0 alpha0^2, lengths in 1/(m0 alpha0). A prescribed z-polarized field is
classical and spatially uniform. Axially symmetric L=0,1,2 Galerkin propagation
is NOT outgoing-wave scattering, field propagation, or physical energy recovery.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment

from . import stage3_response as s3
from .stage2_svm import CoulombCG, exact_dimer, run_case

ROOT=Path(__file__).resolve().parents[2]
PROPERTY=Path('results/gauge_comparison/emergent_properties')
FIG=Path('results/gauge_comparison/figures')
LADDER=(36,64,96)
CASES=(('I_rank1_matched',1.),('II_rank2_eta_0.5',.5),('II_rank2_eta_1',1.))
MASSES=(0.,.015,.05,.10,.20,-.10)
CHANNEL_NORM=1.e-8


def basis_bank(label,eta,kmax,seed):
    q,v=s3.gauge_terms(label,eta)
    model=CoulombCG((0,1,2),(1.,1.,1.),v)
    ans=run_case((0,1,2),(1.,1.,1.),v,seed=seed,sizes=(kmax,),trial_batch=24,
                 optimized_topologies=4,return_basis=True)
    compact=np.asarray(ans['basis'])
    R=s3.reflection(model)
    # Common form bank symmetry-closed and enriched with broad dissociation forms.
    bank=[]
    cuts=s3._templates(model)
    for j,a in enumerate(compact):
        if j%6==5:
            _,f=cuts[(j//6)%len(cuts)]
            a=model.from_bonds(f*np.exp(-.4-((j//6)%4)*.85))
        bank.extend((a,R.T@a@R))
    return np.asarray(bank)


def tensor_poly(C,ij):
    i,j=ij[:,0],ij[:,1]
    a=C[...,i[:,None],i[None,:]]
    b=C[...,j[:,None],j[None,:]]
    c=C[...,i[:,None],j[None,:]]
    d=C[...,j[:,None],i[None,:]]
    return (2/3)*(a*b+c*d)


def tensor_diff(C,K,ij):
    # Exact directional derivative because tensor_poly is homogeneous quadratic.
    return (tensor_poly(C+K,ij)-tensor_poly(C-K,ij))/2


def quadrupole_blocks(model,bank,Dq,tile=10):
    """Analytic L=2 quadrupole matrix and L=1←L=2 z dipole.

    For Q_ij=(z_i z_j-r_i dot r_j/3), E[Q_ij Q_kl] is a quadratic
    covariance form M(C). Weighted inverse-distance moment is
    M(C) - (1/3)DM(C)[u u^T/v] + (1/5)M(u u^T/v).
    """
    d=model.n-1
    ar=np.array(list(itertools.combinations_with_replacement(range(d),2)))
    dim=len(ar); n=len(bank)
    S=np.empty((n*dim,n*dim)); H=np.empty_like(S)
    pd=np.empty((n*d,n*dim,Dq.shape[1]))
    logdet=np.linalg.slogdet(bank)[1]
    G=model.g
    B=bank[None]
    gb=G@B
    bg=B@G@B
    for ix in range(0,n,tile):
        hi=min(ix+tile,n)
        A=bank[ix:hi,None]
        total=A+B
        C=np.linalg.inv(total)
        ov=np.exp(1.5*(d*np.log(2)+(logdet[ix:hi,None]+logdet[None,:])*.5-
                       np.linalg.slogdet(total)[1]))
        M=tensor_poly(C,ar)
        tbase=3*np.trace(gb-bg@C,axis1=-2,axis2=-1)
        K=C@bg@C
        tensor_kin=tbase[...,None,None]*M-2*tensor_diff(C,K,ar)
        # Applying the first derivative to ket polynomial rotates one or the
        # other polynomial index by G B. The bra/ket cross covariance is C.
        Cg=C@gb.swapaxes(-1,-2)
        a,b=ar[:,0],ar[:,1]
        P=C[...,a[:,None],a[None,:]]
        Q=C[...,b[:,None],b[None,:]]
        U=C[...,a[:,None],b[None,:]]
        V=C[...,b[:,None],a[None,:]]
        K0=Cg[...,a[:,None],a[None,:]]
        K1=Cg[...,b[:,None],b[None,:]]
        K2=Cg[...,a[:,None],b[None,:]]
        K3=Cg[...,b[:,None],a[None,:]]
        tensor_kin+=4/3*(K0*Q+P*K1+K2*V+U*K3)
        tensor_pot=np.zeros_like(M)
        for vec,pot in zip(model.terms,model.v):
            u=np.einsum('abij,j->abi',C,vec,optimize=True)
            var=u@vec
            W=u[...,None]*u[...,None,:]/var[...,None,None]
            tensor_pot+=pot*np.sqrt(2/(np.pi*var))[...,None,None]*(M-tensor_diff(C,W,ar)/3+tensor_poly(W,ar)/5)
        Sv=ov[...,None,None]*M
        Hv=ov[...,None,None]*(tensor_kin+tensor_pot)
        S[ix*dim:hi*dim]=Sv.transpose(0,2,1,3).reshape((hi-ix)*dim,n*dim)
        H[ix*dim:hi*dim]=Hv.transpose(0,2,1,3).reshape((hi-ix)*dim,n*dim)
        CD=C@Dq
        # <p_i z(D) Q_{ab}>=(2/3)[C_{ia}(C D)_b+C_{ib}(C D)_a].
        pq=(2/3)*ov[...,None,None,None]*(C[...,a,None]*CD[...,None,b,:]+C[...,b,None]*CD[...,None,a,:])
        pd[ix*d:hi*d]=pq.transpose(0,2,1,3,4).reshape((hi-ix)*d,n*dim,Dq.shape[1])
    err=float(np.max(abs(H-H.T))/max(1.,np.max(abs(H))))
    if err>1e-8:
        raise ArithmeticError(('quadrupole Hermiticity',err))
    return (S+S.T)*.5,(H+H.T)*.5,pd,err


def block_0p(model,bank,D,tile=24):
    d=model.n-1
    logdet=np.linalg.slogdet(bank)[1]
    r=np.empty((len(bank),len(bank)*d,D.shape[1]))
    for i in range(0,len(bank),tile):
        j=min(i+tile,len(bank))
        cov=np.linalg.inv(bank[i:j,None]+bank[None])
        ov=np.exp(1.5*(d*np.log(2)+(logdet[i:j,None]+logdet[None,:])*.5+np.linalg.slogdet(cov)[1]))
        z=ov[...,None,None]*(cov@D)
        r[i:j]=z.reshape((j-i,len(bank)*d,D.shape[1]))
    return r


def threshold(m,V):
    return min(exact_dimer(m[i],m[j],V[i,j]) for i,j in itertools.combinations(range(3),2))


def diagonalize(label,eta,delta,bank,rank2=False,diagnostic_only=False):
    q,v=s3.gauge_terms(label,eta)
    m=(1.,1-delta,1+delta)
    model=CoulombCG((0,1,2),m,v)
    dip=s3.charged_dipole((0,1,2),m,q)
    S0,H0,_,_=model.kernels(bank,bank)
    Sp,Hp,asym=s3.odd_blocks(model,bank,bank,0)
    Ds=block_0p(model,bank,dip)
    E0,U0,r0=s3.metric_solve(H0,S0)
    Ep,Up,rp=s3.metric_solve(Hp,Sp)
    d01=np.einsum('ia,ijc,jb->abc',U0,Ds,Up,optimize=True)
    gaps=Ep-E0[0]
    if gaps.min()<=1e-9:
        raise ArithmeticError("L=0 reference not below all odd poles")
    D=d01[0]
    trk=2*(D.T*gaps)@D
    exact=2*dip.T@model.g@dip
    inv=2*(D.T/gaps)@D
    norm=np.linalg.norm(trk-exact)/np.linalg.norm(exact)
    th=threshold(m,v)
    data=dict(delta=delta,mass=m,ground_Ritz=float(E0[0]),threshold=float(th),rank0=r0,rank1=rp,
              alpha=inv.tolist(),trk=trk.tolist(),trk_reference=exact.tolist(),trk_relative_error=float(norm),
              mixed_alpha_normalized=float(inv[0,-1]/np.sqrt(inv[0,0]*inv[-1,-1])) if len(inv)>1 else None,
              Sp=Sp,U0=U0,Up=Up,E0=E0,Ep=Ep,d01=d01,odd_hermiticity=asym)
    if rank2:
        Sd,Hd,Dpq,dev=quadrupole_blocks(model,bank,dip)
        Ed,Ud,rd=s3.metric_solve(Hd,Sd)
        data.update(Ed=Ed,rank2=rd,d12=np.einsum('ia,ijc,jb->abc',Up,Dpq,Ud,optimize=True),
                    quadrupole_hermiticity=dev)
    return data


def track_targets(current,reference,j0,th):
    # Same basis & coordinate volume across masses -> same p overlap.
    sig=reference['Up'][:,j0].T@current['Sp']@current['Up']
    a,ids=linear_sum_assignment(-abs(sig)**2)
    out=[]
    for k,j in sorted(zip(a,ids)):
        e=current['Ep'][j]
        g=float(e-current['E0'][0])
        dip=current['d01'][0,j]
        rec=dict(reference_line=int(k),ritz_index=int(j),energy_Ritz=float(e),gap_Ritz=g,
                 dipole_z=dip.tolist(),oscillator_weight=(2*g*dip*dip).tolist(),
                 reference_wavefunction_overlap_squared=float(abs(sig[k,j])**2),
                 below_exact_breakup=bool(e<th-1e-7))
        if len(dip)>1:
            rec['forbidden_to_allowed_oscillator_ratio']=float((dip[1-k]**2)/max(1e-25,dip[k]**2))
        out.append(rec)
    return out


def bright_ref(case,nch,allow_unverified=False):
    d=case['d01'][0]
    below=case['Ep']<case['threshold']-1.e-6
    j=[]
    for a in range(nch):
        # First resolved strongly active state, not whichever numerical pole is strongest.
        take=np.flatnonzero(below & (abs(d[:,a])>=.25))
        if not len(take) and allow_unverified:
            take=np.flatnonzero(abs(d[:,a])>=.25)
        if not len(take):
            raise ArithmeticError('no stable bright target')
        j.append(int(take[0]))
    if len(set(j))!=nch:
        raise ArithmeticError('reference symmetry branch ambiguous')
    return j


def plain(c):
    skip={'Sp','U0','Up','E0','Ep','d01','d12','Ed'}
    return {k:v for k,v in c.items() if k not in skip}


def qbench():
    # Two-body unit Hydrogen-like Coulomb. Check exact lowest D state gap,
    # diagonal Gaussian energy, and one-angular-index dipole identity.
    M=CoulombCG((0,1),(1.,1.,1.),np.array([[1.,-1.,0.],[-1.,1.,0.],[0.,0.,1.]]))
    Q=np.ones((1,1))
    basis=np.geomspace(1.e-4,4.e4,95).reshape(-1,1,1)
    Sd,Hd,Pd,dev=quadrupole_blocks(M,basis,Q)
    E,_,_=s3.metric_solve(Hd,Sd,True)
    diag=float(Hd[44,44]/Sd[44,44])
    a=float(basis[44].item())
    expected=7*a/2-16/(15*np.sqrt(np.pi))*np.sqrt(a)
    cov=1/(2*a)
    assert abs(diag-expected)<1e-8
    np.testing.assert_allclose(Pd[44,44,0],4/3*cov**2,rtol=1e-12)
    np.testing.assert_allclose(E[0],-1/36,rtol=4e-6)
    return dict(hydrogen_D_lowest=float(E[0]),analytic=-1/36,
                d_gaussian_diagonal_absolute_error=abs(diag-expected),p_to_d_moment_absolute_error=abs(float(Pd[44,44,0])-4/3*cov**2),
                max_relative_hermiticity_defect=dev)


def network(c,cutoff,L=(0,1,2)):
    e0=c['E0'][0]
    ev=[c['E0'],c['Ep'],c.get('Ed',np.array([]))]
    keep=[np.flatnonzero(y-e0<cutoff) if a in L else np.array([],dtype=int) for a,y in enumerate(ev)]
    base=np.cumsum([0]+[len(x) for x in keep])
    energy=np.concatenate([ei[i] for ei,i in zip(ev,keep)])-e0
    nch=c['d01'].shape[-1]
    D=np.zeros((nch,len(energy),len(energy)))
    d01=c['d01'][np.ix_(keep[0],keep[1])]
    D[:,base[0]:base[1],base[1]:base[2]]=d01.transpose(2,0,1)
    D[:,base[1]:base[2],base[0]:base[1]]=d01.transpose(2,1,0)
    if len(keep[2]):
        d12=c['d12'][np.ix_(keep[1],keep[2])]
        D[:,base[1]:base[2],base[2]:base[3]]=d12.transpose(2,0,1)
        D[:,base[2]:base[3],base[1]:base[2]]=d12.transpose(2,1,0)
    angular=np.repeat(np.arange(3),np.diff(base))
    index=np.concatenate(keep)
    return dict(e=energy,D=D,angular=angular,index=index,
                above=energy+e0>=c['threshold']-1e-7,
                cut=cutoff,sectors=L,counts=np.diff(base).tolist())


def locate(net,index,L=1):
    q=np.flatnonzero((net['index']==index)&(net['angular']==L))
    if len(q)!=1:
        raise ValueError('target outside cut')
    return int(q[0])


def drivespec(channel,amp,omega,duration,phase=0.,delay=0.):
    return dict(channel=channel,amplitude=amp,omega=omega,duration=duration,phase=phase,delay=delay)


def propagator(net,drives,dt,init=None,offset=0.,sample_every=0):
    energies=net['e']; D=net['D']
    n=len(energies); nch=len(D)
    init=np.asarray(init,dtype=complex) if init is not None else np.eye(n,dtype=complex)[0]
    z=init.copy()
    duration=max(d['duration']+d['delay'] for d in drives)
    N=math.ceil(duration/dt);dt=duration/N
    ph=np.exp(-1j*dt/2*energies)
    spec=[(es,vs.astype(complex)) for es,vs in (eigh(da,check_finite=False) for da in D)]
    D=D.astype(complex)
    def field(t):
        out=np.zeros(nch)
        for d in drives:
            l=t-d['delay']
            if 0<l<d['duration']:
                out[d['channel']]+=d['amplitude']*math.sin(l*math.pi/d['duration'])**2*math.cos(
                    d['omega']*(t+offset)+d['phase'])
        return out
    def update(ch,half_amp):
        U,V=spec[ch]
        # matrices are real, but operations are naturally complex in time.
        return V@(np.exp(1j*dt*half_amp*U)*(V.T@z))
    W=wpos=wneg=0.; fluence=np.zeros(nch)
    last=field(0.); pold=np.real(np.einsum('i,ai->a',z.conj(),D@z))
    norms=0.; above=0.; timeline=[]
    initial_energy=float(np.dot(energies,abs(z)**2))
    for i in range(N):
        t=(i+1)*dt
        f=field(t-.5*dt)
        nz=np.flatnonzero(abs(f)>0)
        z*=ph
        for c in nz[:-1]:
            z=update(c,f[c]*.5)
        if len(nz):
            z=update(nz[-1],f[nz[-1]])
        for c in nz[-2::-1]:
            z=update(c,f[c]*.5)
        z*=ph
        pop=abs(z)**2
        e=field(t)
        p=np.real(np.einsum('i,ai->a',z.conj(),D@z))
        dW=float(-(e-last)@(.5*(p+pold)))
        W+=dW;wpos+=max(dW,0.);wneg+=min(dW,0.)
        fluence+=f*f*dt
        norms=max(norms,abs(pop.sum()-1));above=max(above,float(pop[net['above']].sum()))
        last=e;pold=p
        if sample_every and ((i+1)%sample_every==0 or i+1==N):
            timeline.append((t,float(pop[0]),float(energies@pop),W))
    if norms>1e-8:
        raise ArithmeticError(('pulse norm',norms))
    pop=abs(z)**2
    ene=float(energies@pop)
    return z,dict(dt=dt,total_duration=duration,absolute_start=offset,fluences=fluence.tolist(),
       ground_population=float(pop[0]),maximum_continuum_pseudostate_population=above,
       continuum_pseudostate_population=float(pop[net['above']].sum()),
       sector_population=[float(pop[net['angular']==i].sum()) for i in range(3)],
       initial_internal_energy=initial_energy,final_internal_energy=ene,
       mean_work=W,positive_work_integral=wpos,negative_work_integral=wneg,
       energy_work_discrepancy=float(W-(ene-initial_energy)),max_norm_error=norms,trace=timeline)


def one_drive(net,target,channel,omega,duration,theta,dt,phase=0.,offset=0.,init=None,detuning=0.):
    d=abs(net['D'][channel,0,target])
    if d<1e-6:
        raise ValueError('No resonant dipole in requested channel.')
    amplitude=4*theta/(d*duration)
    z,r=propagator(net,[drivespec(channel,amplitude,omega+detuning,duration,phase)],dt,
                   init=init,offset=offset)
    r.update(target_population=float(abs(z[target])**2),
             non_target_excitation=max(0.,float(1-abs(z[target])**2-abs(z[0])**2)),
             amplitude=amplitude,rotating_wave_area_reference=theta,detuning=detuning,phase=phase)
    return z,r


def lower_radiation(c,indices):
    rows=[]
    for k in indices:
        e=float(c['Ep'][k]);nch=c['d01'].shape[-1]
        direct=np.zeros(nch)
        edges=[]
        for L, ev, ds, deg in ((0,c['E0'],c['d01'][:,k],1.),
                               (2,c['Ed'],c['d12'][k],2.5)):
            for j,x in enumerate(ev):
                gap=float(e-x)
                if gap<=1e-8:
                    break
                dip=ds[j]
                vals=(4/3)*gap**3*dip*dip*deg
                if L==0 and j==0:
                    direct=vals
                if vals.sum()<1e-10:
                    continue
                edges.append(dict(final_L=L,final_Ritz_index=j,omega_Ritz=gap,z_dipole=dip.tolist(),
                                  angular_factor_m_sum=deg,
                                  gamma_over_m0_alpha0_5=vals.tolist()))
        sums=np.sum([r['gamma_over_m0_alpha0_5'] for r in edges],axis=0) if edges else np.zeros(nch)
        total=float(sums.sum())
        rows.append(dict(odd_index=int(k),excitation_gap_Ritz=e-float(c['E0'][0]),below_exact_breakup=bool(e<c['threshold']-1e-7),
                         channels=edges,E1_sum_over_m0_alpha0_5=total,
                         direct_ground_E1_over_m0_alpha0_5=direct.tolist(),
                         gauge_branch_fractions=(sums/total).tolist() if total>0 else None,
                         lifetime_times_m0_alpha0_5=1/total if total>0 else None))
    return rows


def stark_probe(case,fields,gate=1):
    """Finite-basis dressed response: explicitly no claim of a Stark bound state."""
    net=network(case,10.)
    results=[]
    iD=net['D']
    for f in fields:
        E,U=eigh(np.diag(net['e'])-f*iD[gate],check_finite=False)
        reference=int(np.argmax(abs(U[0,:])**2))
        gaps=E-E[reference]
        omega_gap=gaps[np.arange(len(E))!=reference]
        trans=np.einsum('i,aij,jk->ka',U[:,reference],iD,U,optimize=True)
        ts=trans[np.arange(len(E))!=reference]
        pol=2*(ts.T/omega_gap)@ts
        results.append(dict(field=f,field_channel=gate,E0_dressed_Ritz=float(E[reference]),chosen_reference_index=reference,
                     reference_overlap_ground=float(abs(U[0,reference])**2),alpha_at_bias=pol.tolist(),
                     normalized_cross_response=float(pol[0,1]/np.sqrt(pol[0,0]*pol[1,1]))))
    return results


def response_sweep(spec):
    label,eta,ladder,seed=spec
    start=time.monotonic()
    bank=basis_bank(label,eta,ladder[-1],seed)
    nch=1 if label.startswith('I_') else 2
    refs={}
    out=[]
    for n in ladder:
        forms=bank[:2*n]
        ref=diagonalize(label,eta,0.,forms,rank2=n==ladder[-1])
        j0=bright_ref(ref,nch,allow_unverified=(n!=ladder[-1]))
        refs[n]=ref
        masses=MASSES if n==ladder[-1] else (0.,.10)
        for delta in masses:
            rt=ref if delta==0 else diagonalize(label,eta,delta,forms,rank2=n==ladder[-1] and delta in (.10,))
            row=plain(rt)
            row['lines']=track_targets(rt,ref,j0,rt['threshold'])
            row['basis_form_pairs']=n
            out.append(row)
        if n==ladder[-1]:
            latest=[x for x in out if x['basis_form_pairs']==n]
            xp=next(x for x in latest if x['delta']==.10)
            xm=next(x for x in latest if x['delta']==-.10)
            phase=np.diag([1.,-1.]) if nch==2 else np.eye(1)
            reflect=phase@np.asarray(xm['alpha'])@phase
            reflection_error=float(np.linalg.norm(np.asarray(xp['alpha'])-reflect)/np.linalg.norm(reflect))
            # A nonorthogonal star-coordinate reflection and metric truncation
            # induce slight roundoff/basis-conditioning asymmetry.
            assert reflection_error<2e-4, reflection_error
            equal=latest[0]
            if nch==2:
                assert abs(equal['mixed_alpha_normalized'])<1e-5
                assert max(x['forbidden_to_allowed_oscillator_ratio'] for x in equal['lines'])<1e-8
    result=dict(candidate=label,eta=eta,seed=seed,basis_ladder=ladder,rows=out,reflection_swap_relative_covariance_error=reflection_error,
                stage3_replication_note="Reflection augmentation keeps exact equal-mass parity while broken-mass lines tracked by global-vector overlaps.")
    if label!='I_rank1_matched':
        result['projected_dc_bias_channel1']=stark_probe(refs[ladder[-1]],(-.08,-.03,0.,.03,.08))
    print('response',label,'seed',seed,'mass sweep',float(time.monotonic()-start),'s',file=sys.stderr,flush=True)
    return result,bank


def _record_driven(net,drives,dt,targets,*,offset=0.,init=None):
    z,r=propagator(net,drives,dt,offset=offset,init=init)
    r.update(target_populations=[float(abs(z[k])**2) for k in targets],drives=drives)
    r['other_populations']=max(0.,1-r['ground_population']-sum(r['target_populations']))
    return z,r


def selective_suite(case,indices,channel=0,duration=72.,dt=.035,extended=False):
    net=network(case,13.)
    ids=[locate(net,i) for i in indices]
    t=ids[channel];omega=float(net['e'][t])
    ans=dict(duration=duration,base_step=dt,base_cutoff=net['cut'],sector_counts=net['counts'],
             omega_Ritz=omega,target_idx=t,target_branches=indices,
             breakup_from_ground_Ritz=float(case['threshold']-case['E0'][0]),
             one_photon_below_breakup=bool(omega<case['threshold']-case['E0'][0]),
             two_photon_above_breakup=bool(2*omega>case['threshold']-case['E0'][0]))
    theta=np.pi/2
    op=lambda n,z,tr,d,ph=0.,aw=0.:one_drive(n,tr,channel,omega,z,theta,d,phase=ph,detuning=aw)[1]
    ans['time_scan']=[op(net,T,t,dt) for T in ((36.,duration,1.667*duration) if extended else (duration,))]
    ans['time_scan_duration']=[r['total_duration'] for r in ans['time_scan']]
    ans['detuning_scan']=[]
    for f in (-8,-4,-2,-1,0.,1,2,4,8) if extended else (-4,0.,4):
        r=op(net,duration,t,dt,aw=f/duration)
        ans['detuning_scan'].append(r|dict(detuning_times_duration=f))
    for a in (.1,.4,math.pi/4,math.pi/2,math.pi*.70) if extended else (math.pi/4,math.pi/2):
        _,r=one_drive(net,t,channel,omega,duration,a,dt)
        ans.setdefault('area_scan',[]).append(r)
    variants=[('L01',network(case,13.,(0,1)),dt),
              ('L012',net,dt),('L012_dt_half',net,dt/2),
              ('L012_higher_cut',network(case,18.),dt)]
    ans['space_time_checks']=[dict(variant=name,sector_counts=nw['counts'],cutoff=nw['cut'],
              **op(nw,duration,locate(nw,indices[channel]),h)) for name,nw,h in variants]
    if len(ids)==2:
        a=[4*theta/(abs(net['D'][a,0,tt])*duration) for a,tt in enumerate(ids)]
        freqs=net['e'][ids]
        T=duration
        # Simultaneous pulse fair-control uses computed input field fluence.
        # Five samples per represented Rabi cycle under the same physical time mesh.
        one=[drivespec(channel,a[channel],freqs[channel],T)]
        both=[drivespec(b,a[b],freqs[b],T) for b in range(2)]
        _,base=_record_driven(net,one,dt,ids)
        _,dual=_record_driven(net,both,dt,ids)
        mag=np.sqrt(sum(base['fluences'])/sum(dual['fluences']))
        simultaneous_equal=[d | {'amplitude':float(mag*d['amplitude'])} for d in both]
        shift=both[1] | {"delay":T}
        _,dual_equal=_record_driven(net,simultaneous_equal,dt,ids)
        _,seq=_record_driven(net,[both[0],shift],dt,ids)
        seq_mag=np.sqrt(sum(base['fluences'])/sum(seq['fluences']))
        _,seq_equal=_record_driven(net,[d|{'amplitude':float(seq_mag*d['amplitude'])} for d in [both[0],shift]],dt,ids)
        other=1-channel
        wrong=[drivespec(other,a[channel],omega,T)]
        _,ctrl=_record_driven(net,wrong,dt,ids)
        ans.update(protocols=[base|{'protocol':'single_reference'},dual|{'protocol':'dual_individual_pi_simultaneous'},
                     dual_equal|{'protocol':'dual_simultaneous_equal_total_fluence'},
                     seq|{'protocol':'dual_individual_pi_sequential_0_then_1'},
                     seq_equal|{'protocol':'dual_sequential_equal_total_fluence'},
                     ctrl|{'protocol':'wrong_gauge_same_amplitude_and_frequency'}],
                   fluence_interpretation='Sum integral of classical field amplitude squared; proxy only for equal canonical far-field irradiation geometry, not actual incident energy in this model.')
    return ans


def reverse_suite(case,idx,channel=0,T=110.,dt=.04):
    net=network(case,13.);ix=locate(net,idx)
    omega=float(net['e'][ix]); d=abs(net['D'][channel,ix,0])
    data=[]
    hold=13.
    burn=lambda x:np.exp(-1j*net['e']*x*hold)
    for theta in (math.pi/4,math.pi/2):
        amp=4*theta/(d*T)
        forward,r1=one_drive(net,ix,channel,omega,T,theta,dt)
        init=forward*burn(1)
        # phase is keyed to continuous carrier. Nominal pi-compensation is
        # prespecified; it is not a global exact reversal of H(t).
        scans=[]
        for phase in np.arange(12)*math.pi/6:
            z,r2=one_drive(net,ix,channel,omega,T,theta,dt,
                           phase=float(phase),offset=T+hold,init=init)
            scans.append(dict(**r2,ground_population_after_charged_pulse=r1['ground_population'],
                         net_field_work=r1['mean_work']+r2['mean_work'],
                         net_energy_work_error=r1['mean_work']+r2['mean_work']-r2['final_internal_energy']))
        best=max(scans,key=lambda x:x['ground_population'])
        _,step_half=one_drive(net,ix,channel,omega,T,theta,dt/2)
        fhalf,_=one_drive(net,ix,channel,omega,T,theta,dt/2)
        # Refine the same predeclared nominal echo, not an independently
        # optimized phase in the smaller-step result.
        _,hhalf=one_drive(net,ix,channel,omega,T,theta,dt/2,
                          phase=math.pi,offset=T+hold,init=fhalf*burn(1))
        cycles=[]
        state=np.eye(len(net['e']),dtype=complex)[0]
        field_phase=0.
        Wsum=0.
        for j in range(1,5):
            tau=(j-1)*(2*T+hold)
            state,up=one_drive(net,ix,channel,omega,T,theta,dt,
                               init=state,offset=tau)
            state*=burn(1)
            state,rv=one_drive(net,ix,channel,omega,T,theta,dt,
                               init=state,offset=tau+T+hold,phase=math.pi)
            Wsum+=up['mean_work']+rv['mean_work']
            cycles.append(dict(cycle=j,ground_population=rv['ground_population'],target_population=rv['target_population'],
                              residual_energy=rv['final_internal_energy'],net_work_accumulated=Wsum,
                              cumulative_work_error=Wsum-rv['final_internal_energy']))
        data.append(dict(area_reference=theta,amplitude=float(amp),forward=r1,
                    idling_time=hold,restore_nominal_pi_compensation=scans[6],
                    wrong_zero_phase_control=scans[0],best_phase_scan_diagnostic=best,
                    phase_scan=scans,repeated_nominal_echo=cycles,
                    dt_half_forward_population=step_half['target_population'],
                    dt_half_nominal_recovery=hhalf['ground_population']))
    return dict(omega_Ritz=omega,gauge_channel=channel,sector_counts=net['counts'],pulse_duration=T,
                records=data,scope='Population recovered in a finite projected model with prescribed drive and no radiative backreaction. Negative work during return means energy transferred to the prescribed-source accounting, not measured recovered radiation.')


def _radiative_report(case,idxs,T=110.):
    rows=lower_radiation(case,idxs)
    for r in rows:
        coeff=r['E1_sum_over_m0_alpha0_5']
        if coeff>0:
            r.update(dimensionless_hold_duration=T,
                    at_1percent_E1_loss_alpha0_max=float((-np.log(.99)/(coeff*T))**(1/3)),
                    leading_E1_survival_for_fully_excited_hold=[
                        dict(alpha0=a,probability=float(np.exp(-coeff*T*a**3))) for a in (.005,.01,.03,.05)])
    return rows


def echo_robustness(ladder):
    rows=[]
    T=110.; hold=13.; dt=.04
    for label,eta in CASES[1:]:
        ch=0 if eta==.5 else 1
        reference=None
        for seed,n in ((329,ladder[-1]),(329,ladder[-2]),(1171,ladder[-1])):
            # Build all prefixes to the same longest ordering as production.
            bank=basis_bank(label,eta,ladder[-1],seed)[:2*n]
            rt=diagonalize(label,eta,0.,bank,rank2=True)
            net=network(rt,13.)
            idx=locate(net,bright_ref(rt,2)[ch])
            w=float(net['e'][idx])
            amp=math.pi/(T*abs(net['D'][ch,0,idx]))
            if reference is None:
                reference=(w,amp)
            for fixed in ((False,True) if (seed,n)!=(329,ladder[-1]) else (False,)):
                driver=(float(reference[0]),float(reference[1])) if fixed else (w,float(amp))
                vec,up=_record_driven(net,[drivespec(ch,driver[1],driver[0],T)],dt,[idx])
                vec*=np.exp(-1j*net['e']*hold)
                _,down=_record_driven(net,[drivespec(ch,driver[1],driver[0],T,math.pi)],dt,[idx],offset=T+hold,init=vec)
                _,wrong=_record_driven(net,[drivespec(ch,driver[1],driver[0],T,0.)],dt,[idx],offset=T+hold,init=vec)
                rows.append(dict(candidate=label,eta=eta,seed=seed,form_pairs=n,fixed_primary_carrier=fixed,
                    line_Ritz=w,applied_frequency=driver[0],amplitude=driver[1],forward=up,return_pi=down,wrong_zero_phase=wrong,
                    input_energy_field_work=up['mean_work'],return_field_work=down['mean_work'],
                    end_to_end_energy_balance_error=up['mean_work']+down['mean_work']-down['final_internal_energy']))
    return rows


def calibration_probes(root,ladder):
    """Sensitivity to fixed drives when the numerical or physical reference moves."""
    label,eta=CASES[1]
    B=basis_bank(label,eta,ladder[-1],329)
    larger=diagonalize(label,eta,0.,B,rank2=True)
    tref=bright_ref(larger,2)
    idx=tref[0]
    net=network(larger,13.)
    ti=locate(net,idx)
    T=72.;dt=.035
    freqs=net['e'][[ti,locate(net,tref[1])]]
    w=float(freqs[0]); amp=4*(np.pi/2)/(abs(net['D'][0,0,ti])*T)
    records=[]
    for tag,delta,b0 in (("reference",0.,B),("coarser_fixed_carrier",0.,B[:2*ladder[-2]]),
                         ("mass_mismatch_fixed_carrier",.10,B)):
        test=(larger if tag=="reference" else diagonalize(label,eta,delta,b0,rank2=True))
        nw=network(test,13.)
        parent=test if tag=="coarser_fixed_carrier" else larger
        parents=bright_ref(parent,2)
        ids=[x['ritz_index'] for x in track_targets(test,parent,parents,test['threshold'])]
        target=locate(nw,ids[0])
        _,r=_record_driven(nw,[drivespec(0,amp,w,T)],dt,[target])
        records.append(dict(probe=tag,delta=delta,current_transition_Ritz=float(nw['e'][target]),**r))
    dual=[drivespec(ch,amp,float(freq),T) for ch,freq in enumerate(freqs)]
    _,r=_record_driven(net,dual,dt,[ti,locate(net,tref[1])])
    return dict(candidate=label,seed=329,bright_line=0,numeric_reference_frequency=w,
        equal_per_channel_amplitude_dual=r,probes=records)


def _response_files(root,rows):
    out=root/PROPERTY
    s3._write(out/'symmetry_breaking_response.json',dict(
        units='same dimensionless Coulomb convention as Stage III',
        mass_perturbation='m_A fixed; m_B=1−delta; m_C=1+delta; reflection-closed common basis',
        meaning='Forbidden oscillator ratios are relative to the same overlap-tracked line in its previously allowed channel. Opposite delta reverses static cross-alpha.',
        unresolved=['surrounding-cluster fields','gauge kinetic mixing','strong static field ionization'],cases=rows))


def run(root,ladder=LADDER,workers=2):
    jobs=[(*c,ladder,seed) for c in CASES for seed in ((329,1171) if c[0]!='I_rank1_matched' else (329,))]
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            payload=list(pool.map(response_sweep,jobs))
    else:
        payload=list(map(response_sweep,jobs))
    _response_files(root,[p[0] for p in payload])
    controls=[];rad=[];rep=[]
    for (row,bank) in payload:
        label=row['candidate'];eta=row['eta'];seed=row['seed']
        chan=1 if label=='II_rank2_eta_1' else 0
        if seed!=329:
            continue
        nch=1 if label.startswith('I_') else 2
        ref=diagonalize(label,eta,0.,bank,rank2=True)
        tracked=bright_ref(ref,nch)
        if label!='I_rank1_matched':
            b=diagonalize(label,eta,0.,bank[:2*ladder[-2]],rank2=True)
            prev=bright_ref(b,nch)
        else:
            b=diagonalize(label,eta,0.,bank[:2*ladder[-2]],rank2=True)
            prev=bright_ref(b,nch)
        for delta in ((0.,.10) if nch==2 else (0.,)):
            case=ref if delta==0 else diagonalize(label,eta,delta,bank,rank2=True)
            check=b if delta==0 else diagonalize(label,eta,delta,bank[:2*ladder[-2]],rank2=True)
            lines=track_targets(case,ref,tracked,case['threshold'])
            ls=[r['ritz_index'] for r in lines]
            check_indices=[r['ritz_index'] for r in track_targets(check,b,prev,check['threshold'])]
            base=(label==CASES[1][0] and delta==0.)
            key=dict(candidate=label,eta=eta,delta=delta,seed=seed)
            print('start control',key,file=sys.stderr,flush=True)
            duration=72.
            cnt=selective_suite(case,ls,channel=chan,duration=duration,extended=base)
            cknet=network(check,13.)
            ckidx=locate(cknet,check_indices[chan])
            best=cnt['space_time_checks'][1]
            _,space=one_drive(cknet,ckidx,chan,cknet['e'][ckidx],duration,np.pi/2,.035)
            controls.append(key | cnt | dict(target_gauge_channel=chan,basis_size_check=dict(
                           basis_form_pairs=ladder[-2],coarse_while_retuned=space,
                           lower_basis_frequency_Ritz=float(cknet['e'][ckidx]),
                           target_population_absolute_difference=abs(space['target_population']-best['target_population']))))
            rad.append(key | dict(current_form_pairs=ladder[-1],lower_form_pairs=ladder[-2],
                        E1_rows=_radiative_report(case,ls),lower_basis=_radiative_report(check,check_indices)))
            # Focus reversal protocol on symmetric and broken eta=.5 to avoid
            # a screen of fine-tuned reversal successes.
            if label==CASES[1][0]:
                rep.append(key | reverse_suite(case,ls[chan],channel=chan))
    out=root/PROPERTY
    s3._write(out/'selective_control.json',dict(
        quadrupole_benchmark=qbench(),method='Axial L=0,1,2 Gaussian Ritz network; order-2 split evolution plus exact diagonal free/field substeps.',
        validation='time, energy cutoff and spatial forms changes reported. Pseudostate occupancy not physical ionization.',
        pulse_shape='smooth sin-squared envelope with continuous-phase cosine carrier; RWA area = dipole*amplitude*duration/4',
        cases=controls,fixed_carrier_calibration=calibration_probes(root,ladder)))
    s3._write(out/'reversible_transitions.json',dict(
        method='Finite pulse→idle→same carrier with explicit return phase; fixed wrong-phase control; no time reversal of external field environment.',
        caveat='Work and target population are separate observables; prescribed source does not capture emitted radiation.',
        cases=rep,half_area_echo_basis_and_seed_checks=echo_robustness(ladder)))
    s3._write(out/'radiative_lifetimes.json',dict(
        model='Leading-order canonical-vacuum spontaneous E1 decays from bright L=1 states with all computed energetically lower L=0 and L=2 destinations.',
        prefactor='Gamma/(m0 alpha0^5)=(4/3) Delta^3 sum of squared weighted dipoles; L1 m=0 to L2 sums over m yielding 5/2 times axial element squared.',
        limitations=['No absolute lifetime without m0,alpha0.','Excited energies are Ritz gaps, not measured.',
                     'No E2, M1, higher multipoles, two-boson transitions, environment or backreaction in pulse evolution.',
                     'Computed leading E1 lifetime is conditional; pump/stimulated rates depend on prescribed field.'],
        cases=rad))
    return [p[0] for p in payload],controls,rep,rad


def plot(root,payload):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/stage4-gauge-mpl')
    os.environ.setdefault('XDG_CACHE_HOME','/tmp/stage4-xdg')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows,cnt,rev,rad=payload
    dst=root/FIG; dst.mkdir(exist_ok=True,parents=True)
    fig,ax=plt.subplots(1,2,figsize=(9.5,4),layout='constrained')
    for r in rows:
        if len(r['rows'][0]['alpha'])<2 or r['seed']!=329:continue
        s=sorted([q for q in r['rows'] if q['basis_form_pairs']==r['basis_ladder'][-1]],key=lambda x:x['delta'])
        tag=r['candidate'].split('_')[-1]
        ax[0].plot([x['delta'] for x in s],[x['mixed_alpha_normalized'] for x in s],'o-',label='eta='+tag)
        for i in range(2):
            ax[1].plot([x['delta'] for x in s],
                 [max(1e-10,x['lines'][i]['forbidden_to_allowed_oscillator_ratio']) for x in s],
                 'o-' if i==0 else 's--',label=f'eta={tag}, line {i}')
    ax[0].axhline(0,c='.7',ls='--')
    ax[0].set(xlabel='Mass imbalance delta',ylabel='Normalized static cross-response',title='Broken reflection symmetry')
    ax[1].set(xlabel='Mass imbalance delta',ylabel='Formerly forbidden / allowed strength',yscale='log',title='Leakage into the other field')
    for a in ax:a.legend(fontsize=8)
    fig.savefig(dst/'stage4_broken_symmetry_response.png',dpi=145);plt.close(fig)
    main=next(x for x in cnt if x['candidate']==CASES[1][0] and x['delta']==0.)
    rr=next(x for x in rev if x['delta']==0.)
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    axs[0].plot([q['detuning_times_duration'] for q in main['detuning_scan']],
                [q['target_population'] for q in main['detuning_scan']],'o-')
    axs[0].set(xlabel='Detuning times pulse duration',ylabel='Final target population',title='Single pulse detuning')
    for rec in rr['records']:
        axs[1].plot([x['phase']/np.pi for x in rec['phase_scan']],
                    [x['ground_population'] for x in rec['phase_scan']],'o-',
                    label='Forward area '+('pi/4' if rec['area_reference']<1 else 'pi/2'))
        axs[2].plot([x['cycle'] for x in rec['repeated_nominal_echo']],
                    [x['residual_energy'] for x in rec['repeated_nominal_echo']],'o-',
                    label='Forward area '+('pi/4' if rec['area_reference']<1 else 'pi/2'))
    axs[1].set(xlabel='Return phase / pi',ylabel='Final ground population',title='Return pulse phase control')
    axs[2].set(xlabel='Cycle',ylabel='Residual projected energy',title='Repeated nominal echo')
    axs[1].legend(fontsize=8);axs[2].legend(fontsize=8)
    fig.savefig(dst/'stage4_selective_reversible_control.png',dpi=145);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--ladder',type=int,nargs='+',default=LADDER)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--echo-only',action='store_true',help='Attach cross-basis and cross-seed echo checks to a completed result.')
    p.add_argument('--calibration-only',action='store_true',help='Attach reproducible fixed-carrier checks to an already completed result.')
    a=p.parse_args()
    if len(a.ladder)<2 or list(a.ladder)!=sorted(set(a.ladder)):
        p.error('Provide two or more increasing basis ladder values.')
    if a.echo_only:
        path=a.root/PROPERTY/'reversible_transitions.json'
        obj=json.loads(path.read_text())
        obj['half_area_echo_basis_and_seed_checks']=echo_robustness(tuple(a.ladder))
        s3._write(path,obj)
    elif a.calibration_only:
        path=a.root/PROPERTY/'selective_control.json'
        obj=json.loads(path.read_text())
        obj['fixed_carrier_calibration']=calibration_probes(a.root,tuple(a.ladder))
        s3._write(path,obj)
    else:
        plot(a.root,run(a.root,tuple(a.ladder),a.workers))


if __name__=='__main__':
    main()
