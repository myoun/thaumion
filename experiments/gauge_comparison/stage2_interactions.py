"""Pinned neutral trimer products: first-order Coulomb and asymptotic dispersion."""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.integrate import simpson
from scipy.special import roots_legendre
from scipy.linalg import eigh
from scipy.optimize import minimize

import neutral_trimer as tr

LABELS = ["I_rank1_matched"] + [f"II_rank2_eta_{x:g}" for x in (.25,.5,1.,2.)]
ROOT = Path(__file__).resolve().parents[2]/"results/gauge_comparison"


def charge_data(label):
    if label == LABELS[0]:
        q = np.array([[2.],[-1.],[-1.]])
        gamma = np.array([1.5])
    else:
        eta = float(label.split("_")[-1])
        q = np.array([[2.,0.],[-1.,2.],[-1.,-2.]])
        gamma = np.array([1.,eta])
        v = (q*gamma)@q.T
        gamma *= 3./-v[np.triu_indices(3,1)].min()
    return q, gamma, (q*gamma)@q.T


def trial_basis(m, v, n, seed):
    f = lambda x: tr.kernels(tr.ab_form(x)[None],m,v)[1].item()
    opt = minimize(f,[0.,0.,0.],method="BFGS",options={"gtol":2e-8})
    core = tr.ab_form(opt.x)
    a = [core]
    rng = np.random.default_rng(seed)
    pair,_ = tr.jacobi(m)
    vectors = np.concatenate([pair,[[0.,1.]]])
    L=np.linalg.cholesky(core)
    for i in range(n-1):
        if i%2:
            theta=rng.uniform(0,2*np.pi)
            c,s=np.cos(theta),np.sin(theta)
            R=np.array([[c,-s],[s,c]])
            a.append(L@R@np.diag(np.exp(rng.uniform(-3,3,2)))@R.T@L.T)
        else:
            weights=np.exp(rng.uniform(-5,4,4))
            a.append(np.einsum("p,pi,pj->ij",weights,vectors,vectors))
    return np.array(a)


def marginal(masses, basis, v):
    s,h,t,_=tr.kernels(basis,masses,v)
    w,u=eigh(s)
    u=u[:,w>1e-11*w[-1]]/np.sqrt(w[w>1e-11*w[-1]])
    ev, evec=eigh(u.T@h@u,subset_by_index=[0,0])
    c=u@evec[:,0]
    mass_a,mass_b,mass_c=masses
    ab=mass_a+mass_b
    tot=sum(masses)
    # r_i - R_com expressed in x=r_b-r_a, y=r_c-R_ab.
    sp=np.array([[-mass_b/ab,-mass_c/tot],[mass_a/ab,-mass_c/tot],[0.,ab/tot]])
    pair,_=tr.jacobi(masses)
    idx=np.triu_indices(len(basis))
    cov=np.linalg.inv(basis[idx[0]]+basis[idx[1]])
    weights=(c[:,None]*c[None,:]*s)[idx]*(1+(idx[0]!=idx[1]))
    assert abs(weights.sum()-1)<1e-9
    def variances(q):
        return np.einsum("pi,aij,pj->pa",q,cov,q)
    return float(ev[0]), weights, variances(sp), variances(pair)


def form_factors(k, var, w):
    factors=np.empty((len(var),len(k)))
    for plane,v in enumerate(var):
        for i in range(0,len(k),32):
            factors[plane,i:i+32]=np.exp(-.5*k[i:i+32,None]**2*v)@w
    return factors


def radial_pdf(r, var, w):
    return np.array([np.sqrt(2/np.pi)*r*r*((np.exp(-.5*r[:,None]**2/v)*(v**-1.5))@w)
                     for v in var])


def curve(radius, basis_size, grid_size, cutoff, label, seed=329, masses=(1.,1.,1.)):
    q,gamma,pairmat=charge_data(label)
    v=pairmat[np.triu_indices(3,1)]
    a=trial_basis(masses,v,basis_size,seed)
    e, w, var, varpair=marginal(masses,a,v)
    k, weights=roots_legendre(grid_size)
    k=(1+k)*cutoff/2
    weights*=cutoff/2
    factors=form_factors(k,var,w)
    qf=q.T@factors
    spectral=gamma@(qf*qf)
    potential=(2/np.pi)*np.sinc(radius[:,None]*k/np.pi)@(weights*spectral)
    assert abs((q.T@form_factors(np.array([0.]),var,w)).max())<1e-8
    grid=np.linspace(0,16,241)
    density=radial_pdf(grid,var,w)
    distances=radial_pdf(grid,varpair,w)
    assert np.max(np.abs(simpson(density,x=grid)-1)) < 1e-4
    return dict(isolated_e3=e,radius=radius.tolist(),potential=potential.tolist(),basis_size=basis_size,
                k_quadrature_size=grid_size,k_cutoff=cutoff,
                radial_grid=grid.tolist(),species_radial_probability=density.tolist(),
                channel_radial_charge_distribution=(q.T@density).tolist(),
                pair_distance_probability=distances.tolist(),
                permanent_dipole=[0.]*len(gamma),
                permanent_traceless_quadrupole=[0.]*len(gamma))


def dispersion(gaps, amplitudes, gamma):
    """Amplitudes are bare-charge z matrix elements; p multiplet summed analytically."""
    gaps=np.asarray(gaps); amplitudes=np.asarray(amplitudes)
    z=(amplitudes*gamma)@amplitudes.T
    den=gaps[:,None]+gaps[None,:]
    assert gaps.min()>0 and len(gamma)==amplitudes.shape[1]
    c6=6*np.sum(z*z/den)
    # Independent Casimir-Polder imaginary-frequency integral of trace(alpha^2).
    u,w=roots_legendre(120)
    theta=(1+u)*np.pi/4
    xi=np.tan(theta)
    w=w*np.pi/4/np.cos(theta)**2
    d=amplitudes*np.sqrt(gamma)
    polar=2*np.einsum("fn,na,nb->fab",gaps/(gaps*gaps+xi[:,None]**2),d,d)
    alt=3/np.pi*np.sum(w*np.einsum("fab,fba->f",polar,polar))
    assert abs(c6/alt-1)<2e-5
    return dict(c6_nonretarded=float(c6),frequency_integral=float(alt))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=ROOT/"chemistry/trimer_interactions.json")
    args=p.parse_args()
    r=np.r_[np.linspace(0,9,91), np.geomspace(10,40,16)]
    rows=[]
    for label in LABELS:
        low=curve(r,144,480,70.,label)
        fine=curve(r,256,2700,140.,label)
        low2=curve(r,256,2200,140.,label)
        vals=np.array(fine["potential"])
        diff=float(np.max(np.abs(vals-low2["potential"])))
        assert diff<3e-7,(label,diff)
        mi=int(np.argmin(vals))
        far=np.array(fine["radius"])>=20
        assert np.max(np.abs(vals[far]))<1e-7
        row=dict(candidate=label,frozen_product=fine,coarse=low,
                 max_k_quadrature_difference=diff,
                 max_basis_and_cutoff_difference=float(np.max(np.abs(vals-low["potential"]))),
                 sampled_frozen_minimum=dict(radius=float(r[mi]),energy=float(vals[mi])),
                 frozen_contact_repulsion=float(vals[0]))
        rows.append(row)
        print(label, row["sampled_frozen_minimum"],row["frozen_contact_repulsion"],diff,flush=True)
    output=dict(model="First-order direct Coulomb expectation with a prescribed separation of the two centers of mass; isolated spherical wavefunctions frozen, no exchange, no relaxation or rearrangement. Not the full constrained E6(R)-2E3.",
                inverse_power_tail="No permanent dipole/quadrupole in L=0. Frozen expectation is not a dispersion calculation.",
                rows=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
