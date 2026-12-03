"""Linear dipole response of neutral Coulomb trimers in a correlated Gaussian basis.

Run from the repository root: python -m experiments.gauge_comparison.stage2_response .
The input Gaussian exponent convention is exp(-x^T A x/2), with A repeated
for each Cartesian direction. Odd-parity L=1 functions are z_i times these
Gaussians (one magnetic sublevel; the ground state is a scalar).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from .neutral_trimer import ab_form, jacobi, kernels, threshold


def _basis(m, v, seed, count):
    def obj(x):
        return kernels(ab_form(x)[None], m, v)[1].item()
    opt = minimize(obj, [0.,0.,0.], method="BFGS", options={"gtol":2e-8})
    assert np.isfinite(opt.fun), opt
    central = ab_form(opt.x)
    L = np.linalg.cholesky(central)
    terms, _ = jacobi(m)
    vectors = np.concatenate([terms, [[0.,1.]]])
    rng = np.random.default_rng(seed)
    pool = [central]
    for i in range(count-1):
        if i % 2:
            theta = rng.uniform(0,2*np.pi)
            c,s = np.cos(theta),np.sin(theta)
            rot = np.array([[c,-s],[s,c]])
            B = L@rot@np.diag(np.exp(rng.uniform(-3,3,2)))@rot.T@L.T
        else:
            coeff = np.exp(rng.uniform(-5,4,4))
            B = np.einsum("p,pi,pj->ij",coeff,vectors,vectors)
        pool.append(B)
    return np.array(pool)


def _metric_eigh(h, s, lowest_only=False, tol=2e-11):
    d = np.sqrt(s.diagonal())
    hs = h/d[:,None]/d[None,:]
    ss = s/d[:,None]/d[None,:]
    w,u = eigh(ss, check_finite=False)
    keep = w > tol*w[-1]
    x = u[:,keep] / np.sqrt(w[keep])
    proj = x.T@hs@x
    E,U = eigh((proj+proj.T)/2, subset_by_index=(0,0) if lowest_only else None, check_finite=False)
    return E,(x@U)/d[:,None],int(keep.sum())


def _odd_matrices(basis, masses, interaction):
    """Return p-p S,H and s-p matrix blocks for each Jacobi z-coordinate."""
    terms, G = jacobi(masses)
    A, B = basis[:,None,:,:], basis[None,:,:,:]
    C = np.linalg.inv(A+B)
    det = np.linalg.det(basis)
    S = (4*np.sqrt(det[:,None]*det[None,:])*np.linalg.det(C))**1.5
    X = A@G@B
    Tfactor = 3*np.trace(X@C,axis1=-2,axis2=-1)
    Tk = G - G@B@C - C@A@G + Tfactor[...,None,None]*C + C@(X+X.swapaxes(-1,-2))@C
    var = np.einsum('pi,...ij,pj->...p',terms,C,terms)
    Cl = np.einsum('...ij,pj->...pi',C,terms)
    Pk = np.einsum('...p,...pij,p->...ij', np.sqrt(2/np.pi/var),
                   C[...,None,:,:] - Cl[..., :, :,None]*Cl[..., :,None,:]/(3*var[..., :,None,None]),
                   interaction)
    n = len(basis)
    Sp = (S[...,None,None]*C).transpose(0,2,1,3).reshape(2*n,2*n)
    Hp = (S[...,None,None]*(Tk+Pk)).transpose(0,2,1,3).reshape(2*n,2*n)
    assert np.allclose(Hp,Hp.T,atol=1e-9,rtol=2e-11)
    return (Sp+Sp.T)/2,(Hp+Hp.T)/2,S[...,None,None]*C


def _hydrogen():
    """Independent alpha, gap and oscillator strength benchmark for mu = 1/2."""
    mu=.5
    r = np.geomspace(1e-4,4e4,95)
    a,b = r[:,None],r[None,:]
    c = a+b
    S = (2*np.sqrt(a*b)/c)**1.5
    Ep, U, _ = _metric_eigh(S*(5*a*b/(2*mu*c*c) - np.sqrt(2/np.pi/c)*2/3),S/c)
    Es, V, _ = _metric_eigh(S*(3*a*b/(2*mu*c)-np.sqrt(2*c/np.pi)), S, True)
    d = (V[:,0]@(S/c))@U
    de = Ep-Es[0]
    alpha = float(2*np.sum(d*d/de))
    trk = float(2*np.sum(d*d*de))
    assert abs(alpha/(4.5/mu**3)-1) < 2e-5
    assert abs(de[0]/(3*mu/8)-1) < 2e-5
    assert abs(trk*mu-1) < 2e-5
    return {'reduced_mass':mu,'alpha_computed':alpha,'alpha_exact':4.5/mu**3,
            'lowest_L1_gap':float(de[0]),'lowest_L1_gap_exact':3*mu/8,'trk':trk,'trk_exact':1/mu}


def _exchange_overlaps(basis):
    # B <-> C at equal masses; Jacobi x=r_B-r_A, y=r_C-(r_A+r_B)/2.
    P = np.array([[.5,1.],[.75,-.5]])
    flipped = P.T@basis@P
    C = np.linalg.inv(basis[:,None,:,:]+flipped[None,:,:,:])
    det = np.linalg.det(basis)
    S = (4*np.sqrt(det[:,None]*det[None,:])*np.linalg.det(C))**1.5
    n=len(basis)
    Sp = (S[...,None,None]*(C@P.T)).transpose(0,2,1,3).reshape(2*n,2*n)
    assert np.allclose(S,S.T) and np.allclose(Sp,Sp.T)
    return S,Sp


def _response(basis,m,v,D):
    S,H,_,_ = kernels(basis,m,v)
    E, U, rank_s = _metric_eigh(H,S,True)
    Sp,Hp,Dsp = _odd_matrices(basis,m,v)
    Ep,X,rank_p = _metric_eigh(Hp,Sp)
    gaps = Ep-E[0]
    if gaps.min() <= 0:
        raise ValueError("L=1 variational energy is below the L=0 variational ground state")
    f = np.einsum('i,ijuv,ua->jva',U[:,0],Dsp,D).reshape(2*len(basis),D.shape[1])
    dips = X.T@f
    alpha = 2*(dips.T/gaps)@dips
    trk = 2*(dips.T*gaps)@dips
    _,G = jacobi(m)
    ts = 2*D.T@G@D
    # Non-energy-weighted closure as an independent check of the odd basis.
    terms,_ = jacobi(m)
    covariance = np.linalg.inv(basis[:,None,:,:]+basis[None,:,:,:])
    exact_d2 = np.einsum('i,ij,ijuv,ua,vb,j->ab',U[:,0],S,covariance,D,D,U[:,0],optimize=True)
    signed_error = np.linalg.norm(ts-trk)/np.linalg.norm(ts)
    closure_err = np.linalg.norm(exact_d2-dips.T@dips)/np.linalg.norm(exact_d2)
    c6 = float(6*np.sum((dips@dips.T)**2/(gaps[:,None]+gaps[None,:])))
    lowest = min(threshold(m,v).values())
    S_ex, Sp_ex = _exchange_overlaps(basis)
    ground_parity = float(U[:,0]@S_ex@U[:,0])
    odd_parities = np.einsum('in,in->n',X,Sp_ex@X)
    assert ground_parity > .999
    channels = np.array([1,-1])[:D.shape[1]]
    # Classify only nearly pure bound states. Continuum pseudostate parity can
    # mix arbitrarily in a near-degenerate energy cluster.
    bounds = np.where(Ep<lowest)[0]
    records = []
    for i in bounds:
        parity = (1 if odd_parities[i] > .9 else -1 if odd_parities[i] < -.9 else 0)
        allowed = [int(a) for a in np.where(channels==parity)[0]]
        records.append({'energy_upper':float(Ep[i]),'gap_Ritz':float(gaps[i]),
            'dipole_z':dips[i].tolist(),'exchange_expectation':float(odd_parities[i]),
            'exchange_parity':parity if parity else None, 'symmetry_allowed_channel_indices':allowed,
            'dipole_allowed_resolved':any(abs(dips[i,a])>1e-5 for a in allowed)})
    active_gaps = [row['gap_Ritz'] for row in records if row['dipole_allowed_resolved']]
    assert np.min(np.linalg.eigvalsh(alpha)) > 0
    assert signed_error < .01 and closure_err < .01
    return {'basis_size':len(basis),'L0_overlap_rank':rank_s,'L1_overlap_rank_z':rank_p,
            'ground_energy_upper':float(E[0]),'lowest_odd_energy_upper':float(Ep[0]),
            'lowest_dipole_active_gap_Ritz':min(active_gaps) if active_gaps else None,
            'exchange_ground_expectation':ground_parity,
            'odd_Ritz_states_below_exact_breakup':records,
            'dissociation_threshold':float(lowest),'alpha_static':alpha.tolist(),
            'alpha_eigenvalues':np.linalg.eigvalsh(alpha).tolist(),'trk_numerical':trk.tolist(),
            'trk_exact':ts.tolist(),'trk_relative_error':float(signed_error),'closure_relative_error':float(closure_err),
            'C6_same_species':c6,'deltas':gaps.tolist(),'transition_dipoles':dips.tolist()}


def run(root: Path, counts=(144,256,321)):
    q2=np.array([[2,0],[-1,2],[-1,-2]])
    q1=np.array([[2],[-1],[-1]])
    benchmark = _hydrogen()
    out = {'units': 'hbar=c=1; length 1/(m0*alpha0), energy m0*alpha0^2',
           'normalization':'Deepest pair-potential coefficient -3; charges gauge-weighted by sqrt(eta) and sqrt(pair scale).',
           'method':'Scalar L=0 ground state; one Cartesian L=1 transition sector; pseudostates approximate continuum. Static response is linear, not a finite-field Stark bound state.',
           'C6':'Second-order nonretarded isotropic identical-cluster dipole dispersion in the weighted gauge convention.',
           'exchange_symmetry':'Equal-mass B<->C keeps gauge channel 0 even and flips channel 1; exact cross-alpha vanishes. Off-diagonal response is a basis diagnostic.',
           'hydrogen_benchmark':benchmark,'cases':[]}
    for label,q,eta in [("I_rank1_matched",q1,1.),*[(f"II_rank2_eta_{e:g}",q2,e) for e in (.25,.5,1.,2.)]]:
        weights = np.array([1.,eta])[:q.shape[1]]
        gram=(q*weights)@q.T
        v=gram[[0,0,1],[1,2,2]].astype(float)
        scale = 3./(-v.min())
        q_weighted = q*np.sqrt(scale*weights)
        v*=scale
        m=(1.,1.,1.)
        D = np.stack(((q_weighted[1]-q_weighted[0])/2,q_weighted[2]))
        forms = _basis(m,v,329,max(counts))
        l = [_response(forms[:n],m,v,D) for n in counts]
        assert all(a['ground_energy_upper']>=b['ground_energy_upper']-1e-7 for a,b in zip(l,l[1:]))
        A,B = [np.asarray(x['alpha_static']) for x in l[-2:]]
        delta_alpha = float(np.linalg.norm(A-B)/np.linalg.norm(B))
        delta_c6 = abs(l[-2]['C6_same_species']/l[-1]['C6_same_species']-1)
        stability = l[-1]['ground_energy_upper']<l[-1]['dissociation_threshold']
        assert stability
        out['cases'].append({'candidate':label,'eta':eta,'scaling':scale,'weighted_charges':q_weighted.tolist(),
            'dipole_z_jacobi_coefficients':D.tolist(),'basis_ladder':l,
            'last_rung_alpha_relative_change':delta_alpha,'last_rung_C6_relative_change':delta_c6,
            'converged_at_one_percent':max(delta_alpha,delta_c6)<.01})
        print(label,'E',l[-1]['ground_energy_upper'],'alpha spectrum',l[-1]['alpha_eigenvalues'],
              'C6',l[-1]['C6_same_species'],'refinement',delta_alpha,delta_c6,
              'odd bound Ritz',len(l[-1]['odd_Ritz_states_below_exact_breakup']),flush=True)
    path = root/'results/gauge_comparison/emergent_properties/trimer_response.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',nargs='?',default='.',type=Path)
    p.add_argument('--counts',type=int,nargs='+',default=[144,256,321])
    a=p.parse_args()
    if len(a.counts)<2 or sorted(set(a.counts))!=a.counts:
        p.error('at least two increasing basis sizes are needed')
    run(a.root,tuple(a.counts))


if __name__ == '__main__':
    main()
