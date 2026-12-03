"""Fragmentation thresholds of A2B2C2 for the stage-II Coulomb Hamiltonian.

Units: hbar=c=1; length 1/(m0 alpha0), energy m0 alpha0^2.
The Hall–Post lower bounds are certified by exact rational positive definiteness
of the leftover kinetic form. Optimizer success alone is never a certificate.
A related upper bound on a constituent ground threshold is not a lower bound
on it; the two columns are propagated separately through every partition.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize

FULL=(2,2,2)
CANDIDATES=(("I_rank1_matched",None), *(("II_rank2_eta_"+f"{eta:g}",eta)
                                        for eta in (.25,.5,1.,2.)))
ROOT=Path(__file__).resolve().parents[2]
DEFAULT_SIZES=(32,72,144)
STAGE1=Path("results/gauge_comparison/few_body/neutral_trimer.json")
OUTPUT=Path("results/gauge_comparison/few_body/fragmentation_thresholds.json")


def label(counts):
    return "".join(s+(str(n) if n>1 else "") for s,n in zip("ABC",counts) if n)


def expand(counts):
    return tuple(i for i,n in enumerate(counts) for _ in range(n))


def compositions(target):
    return tuple(sorted((v for v in product(*(range(n+1) for n in target)) if any(v)),
                        key=lambda v: (sum(v),v)))


@lru_cache(maxsize=None)
def partitions(target):
    """Every unordered species multiset partition with at least two clusters."""
    choices=compositions(target)
    def descend(left,lower):
        if not any(left):
            yield ()
            return
        for i in range(lower,len(choices)):
            v=choices[i]
            if all(a<=b for a,b in zip(v,left)):
                rem=tuple(b-a for a,b in zip(v,left))
                for tail in descend(rem,i):
                    yield (v,*tail)
    return tuple(p for p in descend(target,0) if len(p)>1)


def exact_model(eta):
    charges=((2,),(-1,),(-1,)) if eta is None else ((2,0),(-1,2),(-1,-2))
    scales=(F(1),) if eta is None else (F(1), F(str(eta)))
    gram=tuple(tuple(sum(s*x*y for s,x,y in zip(scales,qi,qj))
                     for qj in charges) for qi in charges)
    scale=F(-3)/min(gram[i][j] for i,j in combinations(range(3),2))
    v=tuple(tuple(g*scale for g in row) for row in gram)
    return charges,v,scale


def dimer(g,mi,mj):
    return -mi*mj/(mi+mj)*min(g,F(0))**2/2


def _psd_exact(kin, pair_maps, allocations):
    """LDL with rational arithmetic in p_j=e_j-e_last coordinates."""
    dim=len(kin)
    mat=[[kin[i][j]-sum(w*d[i]*d[j] for d,w in zip(pair_maps,allocations))
          for j in range(dim)] for i in range(dim)]
    piv=[]
    for j in range(dim):
        v=mat[j][j]
        if v<=0:
            return False,piv
        piv.append(v)
        for i in range(j+1,dim):
            for k in range(j+1,dim):
                mat[i][k]-=mat[i][j]*mat[j][k]/v
    return True,piv


def hall_post(species,masses_species,v):
    """Split kinetic into attractive pair terms plus nonnegative remainder.

    In the p_tot=0 subspace drop all repulsive potentials. Allocate w_ij > 0
    to T_ij = .5 w_ij (p_i/m_i - p_j/m_j)^2. Its two-body infimum is
    -g_ij^2/[2 w_ij (1/m_i+1/m_j)^2]; motion of spectators has no effect
    because their fixed momenta merely shift the relative momentum.
    """
    masses=tuple(masses_species[s] for s in species)
    n=len(masses)
    terms=[]
    for i,j in combinations(range(n),2):
        g=v[species[i]][species[j]]
        if g<0:
            c=g*g/2/(1/masses[i]+1/masses[j])**2
            d=tuple(F(i==k)/masses[i]-F(j==k)/masses[j] for k in range(n))
            terms.append((i,j,c,d))
    if not terms:
        return F(0),dict(method="nonnegative_hamiltonian")
    exact_base=tuple(masses[i]*masses[j]/sum(masses) for i,j,_,_ in terms)
    cn=tuple(c for _,_,c,_ in terms)
    natural=-sum(c/w for c,w in zip(cn,exact_base))
    best=natural
    ans=dict(method="exact-natural-pair-allocation", natural_lower=float(natural),
             natural_weight=[str(x) for x in exact_base], weights=[str(x) for x in exact_base],
             pair_indices=[[i,j] for i,j,_,_ in terms])
    # Rational subspace coordinates for certification, orthonormal coordinates
    # for stable numerical optimization. Natural allocation always valid by
    # T_int = sum_{all i<j} m_i m_j/(2 Mtot) (p_i/m_i-p_j/m_j)^2.
    pd=tuple(tuple(d[k]-d[-1] for k in range(n-1)) for _,_,_,d in terms)
    kin=[[F(i==j)/masses[i]+1/masses[-1] for j in range(n-1)] for i in range(n-1)]
    P=null_space(np.ones((1,n)))
    diag=np.diag([1/float(m) for m in masses])
    base_norm=P.T@diag@P
    ds=np.asarray([[float(x) for x in d] for _,_,_,d in terms])@P
    forms=np.einsum("pi,pj->pij",ds,ds)
    cns=np.array(cn,dtype=float)
    W=np.array(exact_base,dtype=float)
    obj=lambda w: np.sum(cns/w)
    grad=lambda w: -cns/(w*w)
    def slack(w):
        return base_norm - np.tensordot(w,forms,axes=1)
    def cone(w):
        return float(np.linalg.eigvalsh(slack(w))[0] - 1e-6)
    def cone_jac(w):
        _,V=np.linalg.eigh(slack(w))
        return -np.einsum("i,pij,j->p",V[:,0],forms,V[:,0])
    constraints={'type':'ineq','fun':cone,'jac':cone_jac}
    # Numerical search is used only to propose weights, never to verify them.
    from warnings import catch_warnings, filterwarnings
    with catch_warnings():
        filterwarnings("ignore",message="Values in x were outside bounds")
        opt=minimize(obj,.95*W,jac=grad,method="SLSQP",
                     bounds=[(w0*.03,float(3*sum(masses))) for w0 in W],
                     constraints=constraints, options={'ftol':2e-10,'maxiter':500})
    if np.all(np.isfinite(opt.x)):
        for factor in (F(999999,1000000),F(9999,10000),F(999,1000),F(99,100)):
            ws=tuple(F(round(float(w)*10**9),10**9)*factor for w in opt.x)
            if min(ws)<=0:
                break
            verified,piv=_psd_exact(kin,pd,ws)
            if verified:
                value=-sum(c/w for c,w in zip(cn,ws))
                if value>best:
                    best=value
                    ans.update(method="optimized-pair-allocation-exact-LDL",
                               weights=[str(x) for x in ws],
                               exact_positive_LDL_pivots=[str(p) for p in piv],
                               minimum_float_slack_eigenvalue=float(np.linalg.eigvalsh(slack(np.array(ws,dtype=float)))[0]))
                break
    return best,ans


def _attraction_components(species,v):
    sets=[{i} for i in range(len(species))]
    for i,j in combinations(range(len(species)),2):
        if v[species[i]][species[j]]<0:
            a=next(x for x in sets if i in x)
            b=next(x for x in sets if j in x)
            if a is not b:
                sets.remove(b)
                a.update(b)
    return [tuple(sum(species[i]==s for i in x) for s in range(3)) for x in sets]


def _prefilled_abc(candidate,m):
    if not np.allclose(m,[1,1,1],rtol=0,atol=0):
        return []
    rows=json.loads((ROOT/STAGE1).read_text())['cases']
    return [dict(seed=a['seed'],basis_ladder=[dict(basis_size=row['basis_size'],
                 energy_upper=row['energy_upper'],overlap_rank=row['overlap_rank'])
                 for row in a['basis_ladder']], source=STAGE1.as_posix())
            for a in rows if a['candidate']==candidate and a['masses']==[1.,1.,1.]]


def _solve_task(job):
    candidate,m,v,counts,seeds,sizes=job
    if counts==(1,1,1):
        prior=_prefilled_abc(candidate,m)
        if prior:
            return counts,[trial | {'solved_counts':counts} for trial in prior]
    from stage2_svm import run_case
    trials=[]
    for seed in seeds:
        row=run_case(expand(counts),np.asarray(m,dtype=float),np.asarray(v,dtype=float),
                     seed=seed,sizes=sizes,trial_batch=24,optimized_topologies=4)
        keep=('seed','basis_ladder','single_gaussian','single_gaussian_energy_upper')
        trials.append({k:row[k] for k in keep if k in row}|{'seed':seed,'solved_counts':counts})
    return counts,trials


def _prepare(candidate,eta,m):
    charges,v,scale=exact_model(eta)
    fragments=[c for c in compositions(FULL) if c!=FULL]
    def canon(c):
        if m[1]!=m[2]:
            return c
        if eta is None:
            # Rank I: B and C have identical masses and charges. The scalar
            # lowest spatial energy is permutation-symmetric for identical
            # Hamiltonian parameters; labels only change what we call it.
            bc=c[1]+c[2]
            return c[0], (bc+1)//2, bc//2
        # Rank II: interchanging B and C reflects the second charge axis.
        return (c[0],max(c[1:]),min(c[1:]))
    reps=sorted({canon(c) for c in fragments}, key=lambda c:(sum(c),c))
    return charges,v,scale,fragments,canon,reps


def _combine(candidate,eta,m,prepared,solves):
    charges,v,scale,fragments,canon,reps=prepared
    table={}
    for counts in fragments:
        species=expand(counts)
        n=len(species)
        charge=[int(sum(counts[j]*charges[j][i] for j in range(3))) for i in range(len(charges[0]))]
        row=dict(counts=counts,label=label(counts),charge=charge,particle_number=n,
                 spectrum_status="not_certified")
        if n==1:
            low=upper=F(0)
            cert=dict(method="zero_intrinsic_energy")
            row["spectrum_status"]="exact_single"
        elif n==2:
            i,j=species
            low=upper=dimer(v[i][j],m[i],m[j])
            cert=dict(method="exact_hydrogenic")
            row["spectrum_status"]="exact_bound_dimer" if low<0 else "exact_unbound_dimer"
        else:
            sym_rep=canon(counts)
            low,cert=hall_post(expand(sym_rep),m,v)
            cert["symmetry_representative"]=sym_rep
            child_partitions=partitions(counts)
            breakup_low=min(sum(table[c]['low'] for c in p) for p in child_partitions)
            breakup_high=min(sum(table[c]['upper'] for c in p) for p in child_partitions)
            upper=breakup_high
            comps=_attraction_components(species,v)
            trials=solves.get(canon(counts))
            if trials:
                # Trial energies computed in double precision are rounded in the
                # conservative direction with a small explicit roundoff margin.
                variational=min(float(step.get('dilated_energy_upper',step['energy_upper']))
                                for t in trials for step in t['basis_ladder'])
                vupper=F(str(variational+1e-8*max(1,abs(variational))))
                upper=min(upper,vupper)
                row.update(raw_variational_upper=variational, trials=trials,
                           variational_symmetry_representative=canon(counts),
                           variational_roundoff_padding=float(vupper)-variational)
            if len(comps)>1:
                # Inter-component forces are all nonnegative. Each component
                # may be sent to infinity, giving equality with their sum.
                component_lower=sum(table[c]['low'] for c in comps)
                component_upper=sum(table[c]['upper'] for c in comps)
                low=max(low,component_lower)
                upper=min(upper,component_upper)
                row["spectrum_status"]="unbound_at_attraction_graph_partition"
                row["attraction_graph_partition"]=[label(c) for c in comps]
            elif upper<breakup_low:
                row["spectrum_status"]="strictly_bound_against_all_own_partitions"
            elif trials and vupper<breakup_high:
                row["spectrum_status"]="suggestive_but_uncertified_binding"
            row.update(breakup_threshold_lower=float(breakup_low),breakup_threshold_upper=float(breakup_high))
        assert low<=upper,(candidate,row['label'],float(low),float(upper))
        row.update(energy_lower=float(low),energy_upper=float(upper),energy_lower_exact=str(low),
                   lower_certificate=cert)
        table[counts]=dict(low=low,upper=upper,row=row)

    rows=[]
    for p in partitions(FULL):
        charge=[sum(table[c]['row']['charge'][i] for c in p) for i in range(len(charges[0]))]
        assert not any(charge)
        assert tuple(map(sum,zip(*p)))==FULL
        lower=sum(table[c]['low'] for c in p); upper=sum(table[c]['upper'] for c in p)
        rows.append(dict(parts=[label(c) for c in p],counts=p,lower=float(lower),upper=float(upper),
                         lower_exact=str(lower),
                         has_charged_fragments=any(any(table[c]['row']['charge']) for c in p)))
    lowrow=min(rows,key=lambda x:F(x['lower_exact']))
    upperrow=min(rows,key=lambda x:x['upper'])
    charged_upper=min((r for r in rows if r['has_charged_fragments']), key=lambda r:r['upper'])
    neutral_upper=min((r for r in rows if not r['has_charged_fragments']), key=lambda r:r['upper'])
    return dict(candidate=candidate,eta=eta,charges=charges,masses_by_species=list(map(float,m)),
                v_species=[[float(x) for x in row] for row in v],coefficient_scale=float(scale),
                fragments=[table[c]['row'] for c in fragments],partitions=rows,
                threshold_lower=lowrow['lower'],threshold_lower_exact=lowrow['lower_exact'],
                threshold_upper=upperrow['upper'],
                lowest_charged_partition_upper=charged_upper['upper'],
                lowest_charged_partition_upper_parts=charged_upper['parts'],
                lowest_neutral_partition_upper=neutral_upper['upper'],
                lowest_neutral_partition_upper_parts=neutral_upper['parts'],
                threshold_lower_partition=lowrow['parts'],
                threshold_upper_partition=upperrow['parts'],
                threshold_lower_ties=[row['parts'] for row in rows if row['lower_exact']==lowrow['lower_exact']],
                threshold_upper_ties=[row['parts'] for row in rows if abs(row['upper']-upperrow['upper'])<1e-12])


def run(seeds=(2519,9173),sizes=DEFAULT_SIZES,workers=1,include_variational=True,only=None):
    m=(F(1),F(1),F(1))
    out=[]
    for name,eta in CANDIDATES:
        if only and name not in only:
            continue
        t0=time.monotonic()
        prep=_prepare(name,eta,m)
        solve_reps=prep[-1] if eta is not None else [c for c in prep[3] if c[1]>=c[2]]
        jobs=[(name,m,prep[1],c,seeds,sizes) for c in solve_reps if sum(c)>=3 and
              len(_attraction_components(expand(c),prep[1]))==1] if include_variational else []
        if workers>1 and jobs:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                estimates=dict(pool.map(_solve_task,jobs))
        else:
            estimates=dict(map(_solve_task,jobs))
        mapped={}
        for counts, trials in estimates.items():
            mapped.setdefault(prep[4](counts),[]).extend(trials)
        row=_combine(name,eta,m,prep,mapped)
        out.append(row)
        print(f"{name}: {len(row['partitions'])} partitions, {len(jobs)} fragment trial groups, "
              f"threshold [{row['threshold_lower']:.9f}, {row['threshold_upper']:.9f}], "
              f"wall={time.monotonic()-t0:.2f}s", file=sys.stderr, flush=True)
    return dict(units="energy m0 alpha0^2, length 1/(m0 alpha0)",
                spatial_symmetry=("Scalar Coulomb spatial infimum; Gaussian bases symmetrized within named "
                    "species. In rank I B,C masses and couplings coincide, so bottom energies depend only on "
                    "A count and total B+C count. Rank II only uses B,C reflection symmetry."),
                system="A2B2C2",variational=include_variational,seeds=seeds,basis_sizes=sizes,
                interpretation=("The threshold is the minimum over all proper species partitions, neutral or charged. "
                   "A six-body variational upper below threshold_lower certifies stability; below threshold_upper alone does not."),
                cases=out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/OUTPUT)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--sizes',type=int,nargs='+',default=DEFAULT_SIZES)
    parser.add_argument('--seeds',type=int,nargs='+',default=(2519,9173))
    parser.add_argument('--lower-only',action='store_true')
    parser.add_argument('--candidate',action='append')
    args=parser.parse_args()
    data=run(tuple(args.seeds),tuple(args.sizes),args.workers,not args.lower_only,args.candidate)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # Atomic replace avoids publishing a partial file if a solve is interrupted.
    temp=args.output.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    temp.replace(args.output)


if __name__=='__main__':
    main()
