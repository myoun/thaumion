"""Conditional fixed-COM six-body internal Hamiltonian, excluding relative R kinetic."""
from __future__ import annotations
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import erf

from stage2_interactions import charge_data, trial_basis, LABELS
from neutral_trimer import kernels

ROOT=Path(__file__).resolve().parents[2]/"results/gauge_comparison"


def block(a,b):
    z=np.zeros((4,4))
    z[:2,:2]=a
    z[2:,2:]=b
    return z


def make_basis(label, count, extras, seed):
    _,_,g=charge_data(label)
    v=g[np.triu_indices(3,1)]
    trial=trial_basis((1.,1.,1.),v,192,seed)
    S,H,_,_=kernels(trial,(1.,1.,1.),v)
    take=[0]
    for _ in range(count-1):
        ix=np.ix_(take,take)
        e,U=eigh(H[ix],S[ix],subset_by_index=[0,0])
        resid=H[:,take]@U[:,0]-e[0]*(S[:,take]@U[:,0])
        overlap=S[:,take]
        orth=1-np.sum(overlap*np.linalg.solve(S[ix],overlap.T).T,axis=1)
        score=resid**2/np.maximum(.01,(np.diag(H)-e[0])*orth)
        score[(orth<1e-7)]=0.
        score[take]=0.
        take.append(int(np.argmax(score)))
    small=trial[take]
    a=[block(u,v) for u,v in product(small,repeat=2)]
    shift=[np.zeros(4) for _ in a]
    rng=np.random.default_rng(seed+722)
    for k in range(extras):
        i,j=rng.integers(0,count,2)
        A=block(small[i],small[j])
        L=np.linalg.cholesky(A)
        x=rng.normal(0,1,(4,4))
        pert=np.eye(4)+.21*x
        a.append(L@pert@pert.T@L.T)
        d=rng.normal(0,.65,4)
        shift.append(np.linalg.solve(L.T,d))
    return np.array(a), np.array(shift)


def kernel(A,d,label):
    species=[0,1,2,0,1,2]
    com=np.array([0]*3+[1]*3)
    q=np.array([[-.5,-1/3],[.5,-1/3],[0.,2/3]])
    positions=np.array([np.r_[v,np.zeros(2)] for v in q]+[np.r_[np.zeros(2),v] for v in q])
    _,_,g=charge_data(label)
    pairs=list(combinations(range(6),2))
    x=np.array([positions[i]-positions[j] for i,j in pairs])
    offsets=np.array([com[i]-com[j] for i,j in pairs])
    coeffs=np.array([g[species[i],species[j]] for i,j in pairs])
    G=np.diag([1.,.75,1.,.75])
    a,b=A[:,None],A[None,:]
    cov=np.linalg.inv(a+b)
    av=np.einsum("ijk,ik->ij",A,d)
    mv=np.einsum("ijab,ijb->ija",cov,av[:,None]+av[None,:])
    self_exp=np.einsum("ij,ij->i",av,d)
    expo=self_exp[:,None]+self_exp[None,:]-np.einsum("ija,ija->ij",mv,av[:,None]+av[None,:])
    det=np.linalg.det(A)
    S=np.exp(-.5*expo)*(16*np.sqrt(det[:,None]*det[None,:])*np.linalg.det(cov))**1.5
    AkB=a@G@b
    kinetic=3*np.trace(AkB@cov,axis1=-2,axis2=-1)+np.einsum(
        "ija,ijab,ijb->ij",mv-d[:,None,:],AkB,mv-d[None,:,:])
    var=np.einsum("pa,ijab,pb->pij",x,cov,x)
    avg=np.einsum("pa,ija->pij",x,mv)
    return S, kinetic, np.sqrt(var), avg, offsets, coeffs


def potential(mu,sigma):
    u=np.abs(mu)/(np.sqrt(2)*sigma)
    return np.divide(erf(u), np.abs(mu), out=(np.sqrt(2/np.pi)/sigma), where=u>1e-9)


def fixed_curve(label,count,extras,radii,seed=329):
    S,T,sd,avg,offs,g=kernel(*make_basis(label,count,extras,seed),label)
    w,V=eigh(S)
    keep=w>1e-10*w[-1]
    V=V[:,keep]/np.sqrt(w[keep])
    intr=(offs==0)
    h0=(T+np.einsum("p,pij->ij",g[intr],potential(avg[intr],sd[intr])))*S
    K=V.T@h0@V
    e_inf=float(eigh((K+K.T)/2,subset_by_index=[0,0])[0][0])
    rows=[]
    for r in radii:
        v=potential(avg[~intr]+r*offs[~intr,None,None],sd[~intr])
        C=K+V.T@(S*np.einsum("p,pij->ij",g[~intr],v))@V
        val=float(eigh((C+C.T)/2,subset_by_index=[0,0])[0][0])
        rows.append(val)
    return dict(radii=radii.tolist(), pinned_energy=rows, isolated_pair_same_basis=e_inf,
                relative_energy=[x-e_inf for x in rows], basis_count=len(S), overlap_rank=int(sum(keep)))


def main():
    r=np.r_[np.linspace(0,6,25),8,10,14,20]
    result=[]
    for label in LABELS:
        a=fixed_curve(label,10,55,r)
        b=fixed_curve(label,16,100,r)
        # Nestedness is not imposed between differently expanded shifted bases.
        d=np.max(np.abs(np.array(a["relative_energy"])-b["relative_energy"]))
        result.append(dict(candidate=label,coarse=a,fine=b,maximum_curve_difference=float(d)))
        print(label, "asymptote", b["isolated_pair_same_basis"], "min relative", min(b["relative_energy"]),
              "curve difference",d,flush=True)
    out={"method":"Freeze magnitude/orientation of COM-to-COM vector for label partition ABC|ABC; omit its kinetic term, relax internal four Jacobi vectors in shifted correlated Gaussian space. No imposed inter-trimer barrier. Same-basis R=infinity energy used to remove asymptote bias; full independent trimer energies and absolute pinned results retained. Exchange symmetry is not projected.",
         "caution":"A pinned minimum is not a six-body bound-state proof; weak attraction not assigned if it is below basis change. Long range C6 computed separately from dipole spectra.", "rows":result}
    path=ROOT/"chemistry/pinned_relaxation.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
