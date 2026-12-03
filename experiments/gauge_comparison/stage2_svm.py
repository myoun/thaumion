"""Symmetry-projected stochastic Rayleigh--Ritz for translationally invariant Coulomb clusters."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize


def couplings(label, eta=1.):
    """Species Gram matrix including repulsive like-species entries, min unlike=-3."""
    if str(label).startswith("II"):
        q = np.array([[2.,0.],[-1.,2.],[-1.,-2.]])
        wt = np.array([1.,float(eta)])
    else:
        q = np.array([[2.],[-1.],[-1.]])
        wt = np.ones(1)
    v=(q*wt)@q.T
    return v*(3./-np.min(v[np.triu_indices(3,1)]))


def exact_dimer(m_a, m_b, v):
    mu = m_a*m_b/(m_a+m_b)
    return float(-.5*mu*min(v,0.)**2)


def _particle_coordinates(n):
    """Row i maps x=(r_0-r_last,...,r_{n-2}-r_last) to r_i-r_last."""
    return np.vstack((np.eye(n-1), np.zeros((1,n-1))))


class CoulombCG:
    def __init__(self, species, masses_by_species, v_species, boson=True):
        self.species=tuple(map(int,species))
        self.mass_species=np.array(masses_by_species,dtype=float)
        self.V_species=np.asarray(v_species,dtype=float)
        self.m=self.mass_species[list(species)]
        self.n=n=len(self.m)
        if self.n<2 or (self.m<=0).any() or not np.allclose(self.V_species,self.V_species.T):
            raise ValueError("Require n>=2, positive masses and symmetric couplings")
        self.g=np.diag(.5/self.m[:-1])+.5/self.m[-1]
        self.pairs=list(itertools.combinations(range(n),2))
        self.pair_species=['ABC'[self.species[i]]+'ABC'[self.species[j]] for i,j in self.pairs]
        self.pair_labels=[f"{'ABC'[self.species[i]]}{i+1}-{'ABC'[self.species[j]]}{j+1}" for i,j in self.pairs]
        canonical_types=np.array([''.join(sorted(t)) for t in self.pair_species])
        self.pair_orbits=[np.flatnonzero(canonical_types==t) for t in sorted(set(canonical_types))] if boson else []
        coords=_particle_coordinates(n)
        self.terms=np.array([coords[i]-coords[j] for i,j in self.pairs])
        self.outer=self.terms[:,:,None]*self.terms[:,None,:]
        self.v=np.array([self.V_species[self.species[i],self.species[j]] for i,j in self.pairs])
        classes=[np.flatnonzero(np.array(species)==i) for i in sorted(set(species))]
        transforms=[]
        groups=itertools.product(*(list(itertools.permutations(cs)) for cs in classes))
        for case in groups:
            order=np.arange(n)
            for cs, perm in zip(classes,case):
                order[cs]=perm
            order=coords[order]
            transforms.append(order[:-1]-order[-1])
            if not boson:
                break
        self.perm=np.array(transforms)
        self.det_const=(n-1)*math.log(2)

    def from_bonds(self,bonds):
        return np.einsum('...p,pij->...ij',bonds,self.outer,optimize=True)

    def prepare(self,b):
        """Precompute coordinate-permuted copies and basis log determinants."""
        bp=self.perm.transpose(0,2,1)[None]@b[:,None]@self.perm[None]
        sign, det=np.linalg.slogdet(b)
        if not np.all(sign>0):
            raise ValueError("CG basis must be positive definite")
        return bp,det

    def kernels(self,a,b,*,diagonal=False,distances=False,prep_b=None,det_a=None):
        """Return arrays (S,H,T,R2); arbitrary rectangular and pairwise-diagonal batches."""
        bp, det_b=self.prepare(b) if prep_b is None else prep_b
        det_a=np.linalg.slogdet(a)[1] if det_a is None else det_a
        if diagonal:
            ax=a[:,None]
            ld=(det_a+det_b)[:,None]*.5
        else:
            ax=a[:,None,None]
            ld=.5*(det_a[:,None,None]+det_b[None,:,None])
            bp=bp[None]
        c=ax+bp
        cov=np.linalg.inv(c)
        ov=np.exp(1.5*(self.det_const+ld-np.linalg.slogdet(c)[1]))
        # trace(A G B C^-1)=trace(G [A-A C^-1 A]), symmetric and avoids A G B ordering errors.
        tloc=3*np.einsum('ij,...ji->...',self.g,ax-ax@cov@ax,optimize=False)
        var=np.einsum('pi,...ij,pj->...p',self.terms,cov,self.terms,optimize=True)
        vloc=np.einsum('...p,p->...',np.sqrt(2/np.pi/var),self.v,optimize=False)
        sm=ov.mean(axis=-1)
        tm=(ov*tloc).mean(axis=-1)
        hm=tm+(ov*vloc).mean(axis=-1)
        rm=(3*var*ov[...,None]).mean(axis=-2) if distances else None
        if rm is not None:
            # A named-particle operator need not commute with P. Measuring
            # P r_ij^2 P is equivalent to orbit-averaging the pairs first.
            for orbit in self.pair_orbits:
                rm[...,orbit]=rm[...,orbit].mean(axis=-1,keepdims=True)
        return sm,hm,tm,rm


def _solve(s,h,tol=3e-11):
    s=(s+s.T)*.5
    h=(h+h.T)*.5
    w,u=eigh(s,check_finite=False)
    use=w>tol*w[-1]
    y=u[:,use]/np.sqrt(w[use])
    f=y.T@h@y
    e,rot=eigh((f+f.T)*.5,check_finite=False)
    coeff=y@rot[:,0]
    return float(e[0]),coeff,y@rot,e,int(use.sum()),float(w[use][0]/w[-1])


def radial_profiles(model,basis,reference_rms,npoints=161):
    """Analytic radial probability densities of exchange-orbit-averaged pair distances."""
    ov,hm,_,_=model.kernels(basis,basis)
    _,coef,*_=_solve(ov,hm)
    image,logdet=model.prepare(basis)
    x=np.linspace(0.,4.5*max(reference_rms.values()),npoints)
    names=sorted(reference_rms)
    types=np.array([''.join(sorted(t)) for t in model.pair_species])
    pdf={k:np.zeros(x.shape) for k in names}
    signs={k:0. for k in names}
    for i in range(0,len(basis),10):
        chunk=basis[i:i+10]
        mat=chunk[:,None,None]+image[None]
        cov=np.linalg.inv(mat)
        overlap=np.exp(1.5*(model.det_const+(logdet[i:i+len(chunk),None,None]+logdet[None,:,None])/2
                            -np.linalg.slogdet(mat)[1]))
        weight=coef[i:i+len(chunk),None,None]*coef[None,:,None]*overlap/len(model.perm)
        vs=np.einsum('pi,...ij,pj->...p',model.terms,cov,model.terms,optimize=True)
        for key in names:
            val=vs[...,types==key]
            masses=np.broadcast_to(weight[...,None]/val.shape[-1],val.shape).ravel()
            val=val.ravel()
            nonnegligible=np.abs(masses)>1e-18
            val,masses=val[nonnegligible],masses[nonnegligible]
            signs[key]+=float(masses.sum())
            for j in range(0,len(x),16):
                xr=x[j:j+16,None]
                pdf[key][j:j+16] += np.sqrt(2/np.pi)*xr[:,0]**2 * (
                    np.exp(-xr**2/(2*val)) @ (masses/val**1.5))
    p={k:dict(values=pdf[k].tolist(),integrated_mass_on_grid=float(np.trapezoid(pdf[k],x)),
              integrated_second_moment_on_grid=float(np.trapezoid(pdf[k]*x*x,x)),
              exact_total_mass_from_overlap=signs[k],
              minimum_value=float(pdf[k].min()),exact_rms=reference_rms[k]) for k in names}
    return dict(radius=x.tolist(),species_pair_radial_probability_density=p,
                normalization="P(r) integrates to one in dr; each species-pair orbit is uniformly averaged",
                length_unit="1/(m0*alpha0)",density_unit="m0*alpha0",dilation_applied=False)


def _partitions(sizes,n):
    if not sizes:
        yield ()
        return
    available=tuple(range(n)) if isinstance(n,int) else tuple(n)
    first,*rest=sizes
    for group in itertools.combinations(available,first):
        if first==len(available) or first not in rest or available[0] in group:
            for other in _partitions(rest,tuple(i for i in available if i not in group)):
                yield (group,*other)


def _templates(model):
    """Cuts act only as starting widths: all optimized edge weights are nonzero."""
    n=model.n
    e=model.pairs
    charge=model.v
    masses=model.m
    mu=np.array([masses[i]*masses[j]/(masses[i]+masses[j]) for i,j in e])
    pair_scales=np.where(charge<0,.75*(mu*np.minimum(charge,0.))**2,0.)
    unit=max(1e-3,pair_scales.max())
    base=.28*unit/n+pair_scales/n
    out=[('compact',base)]
    seen=set()
    for sizes in ((3,3),(2,2,2),(4,2),(5,1),(3,2,1),(2,2,1,1),(3,2),(4,1),
                  (3,1),(2,2),(2,1,1),(2,1)):
        if sum(sizes)!=n:
            continue
        scored=[]
        for p in _partitions(sizes,n):
            signature=tuple(sorted(tuple(sorted(model.species[i] for i in block)) for block in p))
            if signature in seen:
                continue
            seen.add(signature)
            same=np.array([any(i in block and j in block for block in p) for i,j in e])
            strengths=pair_scales+(.2*unit/n)
            score=float(np.sum(strengths[same]))
            name='balanced_trimers' if signature==((0,1,2),(0,1,2)) else 'partition_'+'_'.join(''.join('ABC'[i] for i in group) for group in signature)
            scored.append((score,name,np.where(same,strengths,unit*.002/n)))
        leaders=sorted(scored,key=lambda x:-x[0])[:4]
        leaders += [row for row in scored if row[1]=='balanced_trimers' and row[1] not in {x[1] for x in leaders}]
        for _,name,weights in leaders:
            out.append((name,weights))
    for k in np.argsort(charge)[:min(3,len(charge))]:
        if charge[k]>=0:
            break
        weights=np.full(len(e),unit*.001/n)
        weights[k]=pair_scales[k]
        out.append(('dimer_atomlike',weights))
    return out


def _optimize_single(model,init,maxiter=65):
    def one(x):
        a=model.from_bonds(np.exp(x))[None]
        s,h,_,_=model.kernels(a,a,diagonal=True)
        # Single-function positive overlap; remains valid for extremely diffuse options.
        return float(h[0]/s[0])
    x=np.log(np.clip(init,1e-8,1e5))
    r=minimize(one,x,method='L-BFGS-B',bounds=[(-16,10)]*len(x),
               options={'maxiter':maxiter,'ftol':2e-10,'gtol':2e-6,'maxls':12})
    if not np.isfinite(r.fun) or r.fun>one(x):
        return model.from_bonds(init),one(x)
    return model.from_bonds(np.exp(r.x)),float(r.fun)


def _draw(rng,model,templates,basis,last_coeff,n,length_flex):
    d=model.n-1
    bank=np.array([x[1] for x in templates])
    counts=(n+2)//3
    pick=rng.integers(0,len(templates),size=counts)
    scale=np.exp(rng.uniform(-length_flex,length_flex,(counts,1)))
    vals=bank[pick]*scale*np.exp(rng.normal(0,1.3,(counts,bank.shape[1])))
    cut=model.from_bonds(vals)
    names=[templates[i][0] for i in pick]
    pick2=rng.choice(len(basis),size=n-counts,replace=True,p=last_coeff)
    ch=np.linalg.cholesky(basis[pick2])
    z=rng.normal(size=(n-counts,d,d))
    rot=np.linalg.qr(z)[0]
    shape=np.exp(rng.normal(0,.83,(n-counts,d)))
    shape *= np.exp(rng.uniform(-1.5,1.5,(n-counts,1)))
    fine=ch@rot
    jitter=(fine*shape[:,None,:])@fine.transpose(0,2,1)
    return np.concatenate((cut,jitter)),names+['full_spd']*len(jitter)


def _summarize(model,basis,s,h):
    e,c,_,_,rank,wmin=_solve(s,h)
    sm,hm,t,r=model.kernels(basis,basis,distances=True)
    kinetic=float(c@t@c)
    if kinetic<=0 or not np.all(np.isfinite(c)):
        raise RuntimeError("Nonphysical variational state")
    p2=np.einsum('i,ijp,j->p',c,r,c,optimize=True)
    scale=(kinetic-e)/(2*kinetic)
    types=sorted(set(''.join(sorted(t)) for t in model.pair_species))
    ptypes=np.array([''.join(sorted(t)) for t in model.pair_species])
    return dict(basis_size=len(basis),energy_upper=e,kinetic=kinetic,virial_relative=float((e+kinetic)/max(1e-100,abs(e))),
                dilation_scale=float(scale),
                dilated_energy_upper=float(-(e-kinetic)**2/(4*kinetic)) if scale>0 else e,
                rms_pair_distance=dict(zip(model.pair_labels,np.sqrt(np.maximum(0,p2)))),
                rms_species_pair_distance={t:float(np.sqrt(np.mean(np.maximum(p2[ptypes==t],0)))) for t in types},
                overlap_rank=rank,normalized_smallest_kept_eigenvalue=wmin,
                matrix_symmetry_error=float(np.max(abs(hm-hm.T))))


def run_case(species,masses_by_species,v_species,seed=329,sizes=(24,48,80,120),
             *, trial_batch=40,boson=True,optimized_topologies=5,length_flex=3.0,
             return_basis=False, min_relative_residual=2e-10, radial=False):
    """Nested Ritz ladder. Bond and SPD proposals only select a basis, not the physical state."""
    rng=np.random.default_rng(seed)
    model=CoulombCG(species,masses_by_species,v_species,boson=boson)
    sizes=sorted(set(map(int,sizes)))
    if min(sizes)<2 or int(trial_batch)<4:
        raise ValueError("Need basis sizes >=2 and trial batches >=4")
    cuts=_templates(model)
    choose=list(range(min(optimized_topologies,len(cuts))))
    for index,(nm,_) in enumerate(cuts):
        if nm=='balanced_trimers' and index not in choose:
            choose.append(index)
    center_opt=[(*_optimize_single(model,cuts[i][1]),cuts[i][0]) for i in choose]
    center_opt.sort(key=lambda x:x[1])
    init=[(center_opt[0][0],center_opt[0][2]+':optimized')]
    if model.n==6 and sizes[0]>=6:
        # Include distinct seed families outright; allowing them only as optional proposals
        # can omit the threshold topology entirely in an unconstrained greedy expansion.
        for nm in ('balanced_trimers','compact'):
            cols=[(a,n) for n,a in cuts if n==nm]
            if cols:
                init.append((model.from_bonds(cols[0][0]),nm+':forced'))
        alt=next(((nm,val) for nm,val in cuts if nm.startswith('partition_') and nm.count('_')>=2),None)
        if alt:
            init.append((model.from_bonds(alt[1]),alt[0]+':forced'))
    b=np.array([row[0] for row in init])
    names=[row[1] for row in init]
    s,h,_,_=model.kernels(b,b)
    results=[]
    rejection_ct=0
    for iteration in range(len(init),sizes[-1]):
        energy,coeff,orth,e_all,_,_=_solve(s,h)
        last=np.square(coeff)*np.diag(s)
        last=np.maximum(last/last.sum(),.12/len(last))
        last/=last.sum()
        c,nm=_draw(rng,model,cuts,b,last,trial_batch,length_flex)
        if iteration==len(init):
            outlier=np.array([row[0] for row in center_opt[1:]]+
                             [model.from_bonds(t[1]) for t in cuts])
            if len(outlier):
                c=np.concatenate((c,outlier))
                nm+=([item[2]+':optimized' for item in center_opt[1:]]+[item[0] for item in cuts])
        bc=model.prepare(c)
        ss,hh,_,_=model.kernels(c,c,diagonal=True,prep_b=bc)
        cs,ch,_,_=model.kernels(b,c,prep_b=bc)
        proj=orth.T@cs
        newnorm=ss-(proj*proj).sum(axis=0)
        safe=newnorm>max(1e-14,min_relative_residual)
        if not np.any(safe):
            rejection_ct+=1
            continue
        coupling=(coeff@ch-energy*(coeff@cs))/np.sqrt(np.maximum(1e-18,newnorm))
        orth_diag=(hh-2*(proj*(orth.T@ch)).sum(axis=0)+(e_all[:,None]*proj*proj).sum(axis=0))/np.maximum(1e-18,newnorm)
        delta=orth_diag-energy
        approx=energy+.5*(delta-np.sqrt(delta**2+4*coupling**2))
        approx[~safe]=np.inf
        sel=np.argmin(approx)
        b=np.concatenate((b,c[[sel]]))
        names.append(nm[sel])
        s=np.block([[s,cs[:,[sel]]],[cs[:,[sel]].T,np.array([[ss[sel]]])]])
        h=np.block([[h,ch[:,[sel]]],[ch[:,[sel]].T,np.array([[hh[sel]]])]])
        if len(b) in sizes or iteration==sizes[-1]-1:
            step=_summarize(model,b,s,h)
            if results and step['energy_upper']>results[-1]['energy_upper']+3e-7:
                raise RuntimeError(f"Non-nested Ritz energy: {results[-1]['energy_upper']} -> {step['energy_upper']}")
            results.append(step)
    if not results:
        results.append(_summarize(model,b,s,h))
    out=dict(species_indices=list(map(int,species)),composition=''.join('ABC'[i] for i in species),
             masses=model.m.tolist(),potential_coefficients=dict(zip(model.pair_labels,model.v)),seed=int(seed),
             permutation_order=len(model.perm),basis_ladder=results,trial_batch=trial_batch,
             final_energy_upper=results[-1]['energy_upper'],
             best_dilated_upper=min(row['dilated_energy_upper'] for row in results),
             candidate_rejection_rounds=rejection_ct,selected_proposals=dict(Counter(names)),
             initial_topologies=[dict(label=n,optimized_gaussian_upper=e) for _,e,n in center_opt],
             quadratic_forms="real SPD precision matrices in star coordinates; projected onto symmetric species exchanges",
             stability_certified=False)
    if radial:
        out['radial_profiles']=radial_profiles(model,b,results[-1]['rms_species_pair_distance'])
    if return_basis:
        out['basis']=b.tolist()
    return out


CASES = (("I_rank1_matched",1.),("II_rank2_eta_0.25",.25),("II_rank2_eta_0.5",.5),
         ("II_rank2_eta_1",1.),("II_rank2_eta_2",2.))


def mass_hierarchy(third=1.):
    return (1.,1.,float(third))


def hexamer_job(job):
    label,eta,third,seed,sizes,batch=job
    row=run_case((0,1,2,0,1,2),mass_hierarchy(third),couplings(label,eta),
                 seed=seed,sizes=sizes,trial_batch=batch)
    return dict(candidate=label,eta=eta,masses_by_species=mass_hierarchy(third),**row)


def write_hexamer(rows,output,config,diagnostics=None):
    rows=sorted(rows,key=lambda z:(z["candidate"],z["masses_by_species"],z["seed"]))
    result=dict(
        definition="Two particles each of A, B and C; Abelian Coulomb pairwise NR Hamiltonian. No fixed geometry.",
        normalization="Min unlike-species coefficient -3. Length 1/(m0*alpha0), energy m0*alpha0^2.",
        symmetrization="Full product of same-species permutation groups; equal bosonic weighting.",
        warnings=["Every variational number is an upper bound, not an exact eigenvalue.",
                  "A finite compact ansatz does not exclude a lower fragment threshold.",
                  "Symmetry projection permits delocalized coherent superpositions of all same-species exchanges.",
                  "Do not infer stability or a bulk equation of state from these values alone."],
        config=config,cases=rows)
    if diagnostics is not None:
        result['exchange_and_radial_diagnostics']=diagnostics
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(output)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("results/gauge_comparison/few_body/neutral_hexamer.json"))
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--sizes",type=int,nargs="+",default=(24,48,72,96))
    p.add_argument("--trial-batch",type=int,default=32)
    p.add_argument("--equal-seeds",type=int,nargs="+",default=(329,1171))
    p.add_argument("--unequal",action="store_true")
    p.add_argument("--refine",type=int,nargs="+",default=[],help="Continue winning equal-mass seeds to these nested sizes")
    p.add_argument('--diagnostics',action='store_true',help='Add rank-I/rank-II eta=1 radial PDFs and a distinguishable rank-I control')
    args=p.parse_args()
    config=dict(sizes=args.sizes,refined_sizes=args.refine,trial_batch=args.trial_batch,equal_seeds=args.equal_seeds,unequal=args.unequal)
    jobs=[(label,eta,1.,seed,tuple(args.sizes),args.trial_batch)
          for label,eta in CASES for seed in args.equal_seeds]
    if args.unequal:
        jobs.extend((label,eta,third,args.equal_seeds[0],tuple(args.sizes),args.trial_batch)
                    for label,eta in (CASES[0],CASES[3]) for third in (.25,4.))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_lookup={pool.submit(hexamer_job,j):j for j in jobs}
        for future in as_completed(future_lookup):
            row=future.result()
            print(row["candidate"],row["masses_by_species"],row["seed"],row["final_energy_upper"],flush=True)
            rows.append(row)
            write_hexamer(rows,args.output,config | {'target_count':len(jobs),'completed_count':len(rows)})
    if args.refine:
        winners={}
        for row in rows:
            label=row['candidate']
            if row['masses_by_species'][2]==1 and (label not in winners or row['final_energy_upper']<winners[label]['final_energy_upper']):
                winners[label]=row
        sizes=tuple(sorted(set(list(args.sizes)+args.refine)))
        jobs2=[(label,r['eta'],1.,r['seed'],sizes,args.trial_batch) for label,r in winners.items()]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(hexamer_job,j):j for j in jobs2}
            completed=0
            for future in as_completed(futures):
                row=future.result()
                old=winners[row['candidate']]
                old96=old['basis_ladder'][-1]
                new96=next(x for x in row['basis_ladder'] if x['basis_size']==old96['basis_size'])
                assert abs(old96['energy_upper']-new96['energy_upper'])<1e-9
                rows[rows.index(old)]=row
                completed+=1
                print('refined',row['candidate'],row['seed'],row['final_energy_upper'],flush=True)
                write_hexamer(rows,args.output,config|{'target_count':len(jobs),'completed_count':len(rows),
                                                     'refinement_target_count':len(jobs2),
                                                     'refinement_completed_count':completed})
    if args.diagnostics:
        invariant_note=("If the lowest bound spatial eigenfunction is unique and nodeless, its permutation "
                        "under identical species leaves it invariant. The exact bosonic and distinguishable "
                        "lowest energies therefore coincide. Spin-1/2 identical pairs may use a singlet spin "
                        "state to realize the same spatially symmetric sector when spin forces are absent; "
                        "this does not apply to spin-polarized spatial antisymmetry.")
        for label in (CASES[0][0],CASES[3][0]):
            winner=min((r for r in rows if r['candidate']==label and r['masses_by_species'][2]==1),
                        key=lambda r:r['final_energy_upper'])
            original=run_case(winner['species_indices'],winner['masses_by_species'],
                              couplings(label,winner['eta']),seed=winner['seed'],
                              sizes=tuple(z['basis_size'] for z in winner['basis_ladder']),
                              trial_batch=args.trial_batch,radial=True)
            assert abs(original['final_energy_upper']-winner['final_energy_upper'])<1e-9
            winner['radial_profiles']=original['radial_profiles']
        control=run_case((0,1,2,0,1,2),(1.,)*3,couplings('I'),
                         seed=args.equal_seeds[0],sizes=tuple(args.sizes),
                         trial_batch=args.trial_batch,boson=False)
        write_hexamer(rows,args.output,config|{'target_count':len(jobs),'completed_count':len(rows),
                                             'refinement_target_count':5 if args.refine else 0,
                                             'refinement_completed_count':5 if args.refine else 0,
                                             'diagnostics':True},
                      dict(exact_symmetry_reason=invariant_note,distinguishable_rank_I_control=control,
                           interpretation="Basis-limited diagnostic, not an exchange energy shift."))
    return rows


if __name__=="__main__":
    main()
