"""Neutral three-body Coulomb pilot with correlated Gaussian Rayleigh-Ritz."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

PAIR = ("AB", "AC", "BC")


def jacobi(m):
    a, b, c = m
    ab = a+b
    terms = np.array([[1., 0.], [b/ab, 1.], [-a/ab, 1.]])
    g = np.diag([ab/(2*a*b), (ab+c)/(2*ab*c)])
    return terms, g


def ab_form(x):
    L = np.array([[np.exp(x[0]), 0.], [x[1], np.exp(x[2])]])
    return L @ L.T


def kernels(basis, masses, v):
    terms, g = jacobi(masses)
    a = basis[:, None, :, :]
    b = basis[None, :, :, :]
    cov = np.linalg.inv(a+b)
    det = np.linalg.det(basis)
    overlap = (4*np.sqrt(det[:, None]*det[None, :])*np.linalg.det(cov))**1.5
    kinetic_local = 3*np.trace(a @ g @ b @ cov, axis1=-2, axis2=-1)
    var = np.einsum("pi,...ij,pj->...p", terms, cov, terms)
    pot_local = np.sqrt(2/np.pi) * (1/np.sqrt(var)) @ v
    h = overlap*(kinetic_local+pot_local)
    return overlap, (h+h.T)/2, kinetic_local*overlap, 3*var*overlap[...,None]


def threshold(masses, v):
    ma, mb, mc = masses
    mu = np.array([ma*mb/(ma+mb), ma*mc/(ma+mc), mb*mc/(mb+mc)])
    return dict(zip(PAIR, -0.5*mu*np.minimum(v, 0)**2))


def solve(basis, m, v):
    s,h,t,r2 = kernels(basis, m, v)
    w, u = eigh(s)
    keep = w > 1e-11*w[-1]
    y = u[:,keep]/np.sqrt(w[keep])
    e, roots = eigh(y.T@h@y, subset_by_index=[0,0])
    coeff = y@roots[:,0]
    kinetic = float(coeff@t@coeff)
    rms = np.sqrt(np.einsum("i,ijp,j->p", coeff,r2,coeff))
    return dict(energy_upper=float(e[0]), virial_relative=float((kinetic+e[0])/abs(e[0])),
                rms_pair_distance=dict(zip(PAIR,rms)), overlap_rank=int(sum(keep)))


def run_case(m, v, seed):
    def one(x):
        return kernels(ab_form(x)[None], m, v)[1].item()
    opt = minimize(one, [0.,0.,0.], method="BFGS",options={"gtol":2e-8})
    assert np.isfinite(opt.fun), opt
    rng = np.random.default_rng(seed)
    terms,_ = jacobi(m)
    vectors = np.concatenate([terms,[[0.,1.]]])
    # Each term is an independently signed SPD form in the Jacobi coordinates.
    # Half the basis is randomized around the optimized compact state, half
    # spans scales (including diffuse atom+ion configurations).
    central = ab_form(opt.x)
    L = np.linalg.cholesky(central)
    pool = []
    for i in range(320):
        if i%2:
            theta = rng.uniform(0,2*np.pi)
            c,s = np.cos(theta),np.sin(theta)
            rot = np.array([[c,-s],[s,c]])
            B = L@rot@np.diag(np.exp(rng.uniform(-3,3,2)))@rot.T@L.T
        else:
            coeff = np.exp(rng.uniform(-5,4,4))
            B = np.einsum("p,pi,pj->ij",coeff,vectors,vectors)
        pool.append(B)
    basis = np.array([central, *pool])
    detail = []
    for n in (24,64,144,256,321):
        ans = solve(basis[:n], m, v)
        detail.append(dict(basis_size=n, **ans))
    ts = threshold(m,v)
    th = min(ts.values())
    for before, after in zip(detail, detail[1:]):
        assert after["energy_upper"] <= before["energy_upper"]+1e-7, detail
    assert detail[-1]["energy_upper"]<=opt.fun+1e-8
    return dict(masses=list(m), potential_coefficients=dict(zip(PAIR,v)), dimer_thresholds=ts,
                deepest_threshold_pair=min(ts,key=ts.get), dissociation_threshold=th,
                single_gaussian_energy_upper=float(opt.fun), single_gaussian_stability_certified=bool(opt.fun<th),
                basis_ladder=detail, stability_certified=bool(detail[-1]["energy_upper"]<th),
                binding_gap_lower_bound=float(th-detail[-1]["energy_upper"]))


def hydrogen_benchmark():
    # Independent Gaussian cusp-convergence check for -nabla^2/(2 mu)-g/r.
    a = np.geomspace(1e-3, 4e4, 85)
    ai, aj = a[:,None], a[None,:]
    c = ai+aj
    s = (2*np.sqrt(ai*aj)/c)**1.5
    kinetic = 3*ai*aj/c  # reduced mass 1/2
    h = s*(kinetic-np.sqrt(2*c/np.pi))  # attractive charge 1
    w,v = eigh(s)
    v = v[:,w>1e-12*w[-1]] / np.sqrt(w[w>1e-12*w[-1]])
    e = float(eigh(v.T@h@v, subset_by_index=[0,0])[0][0])
    assert 0 < e + .25 < 1e-6
    return dict(energy_upper=e, exact=-.25)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path, default=Path("results/gauge_comparison/few_body/neutral_trimer.json"))
    args=p.parse_args()
    q2=np.array([[2,0],[-1,2],[-1,-2]])
    q1=np.array([[2],[-1],[-1]])
    cases=[]
    assert np.linalg.matrix_rank(q2)==2 and np.linalg.matrix_rank(q1)==1
    for label,q,eta in [("I_rank1_matched",q1,1.),*[(f"II_rank2_eta_{e:g}",q2,e) for e in (.25,.5,1.,2.)]]:
        assert np.all(q.sum(axis=0)==0)
        gram=(q*np.array([1.,eta])[:q.shape[1]])@q.T
        v=gram[[0,0,1],[1,2,2]].astype(float)
        v*=3./(-v.min())
        for third_mass in (.25,1.,4.):
            for seed in (329,1171) if third_mass==1 else (329,):
                row=run_case((1.,1.,third_mass),v,seed)
                cases.append(dict(candidate=label,seed=seed,charge_rank=int(np.linalg.matrix_rank(q)),
                                  **row))
    controls = []
    for case in cases:
        if case["masses"][2] != 1:
            continue
        total_attraction = -sum(min(v,0.) for v in case["potential_coefficients"].values())
        scale = 6./total_attraction
        # Exact Coulomb scaling: H(g*v) = g^2 H(v) after rescaling coordinates.
        controls.append(dict(candidate=case["candidate"], seed=case["seed"],
                             coefficient_scale=scale,
                             energy_upper=case["basis_ladder"][-1]["energy_upper"]*scale**2,
                             threshold=case["dissociation_threshold"]*scale**2,
                             gap_lower_bound=case["binding_gap_lower_bound"]*scale**2))
    out=dict(units="hbar=c=1; length 1/(m0*alpha0), energy m0*alpha0^2; species masses in m0",
             normalization="deepest pair-potential coefficient = -3 in each comparison",
             mass_benchmark=hydrogen_benchmark(), cases=cases, equal_total_attraction=controls)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for row in cases:
        e=row["basis_ladder"][-1]["energy_upper"]
        print(f"{row['candidate']:19} mC={row['masses'][2]:4g} seed={row['seed']:4} "
              f"E={e:.8f} threshold={row['dissociation_threshold']:.6f} "
              f"gap>={row['binding_gap_lower_bound']:.8f} certified={row['stability_certified']}")


if __name__=="__main__":
    main()
