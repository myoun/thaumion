"""Stage III: rational spectral-constrained Hall--Post plus refined Ritz partitions.

The optimized rank-one allocations may tilt into spectator momenta. They never
change pair Coulomb couplings; rational LDL, not the floating optimizer,
certifies the discarded kinetic form. Provisional DMC evidence is separate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import null_space

from .stage2_fragments import (FULL, _attraction_components, _prepare, _psd_exact,
                               exact_model, expand, label, partitions)
from .stage2_svm import run_case

HERE=Path('results/gauge_comparison/few_body')
PRIOR=HERE/'fragmentation_thresholds.json'
RAW=HERE/'refinement_trials.json'
RESULT=HERE/'refined_thresholds.json'
HEXAMER=HERE/'neutral_hexamer.json'
DMC=HERE/'charged_fragment_dmc.json'


def certificate(species, v, allocation):
    """Recompute pair infimum and leftover COM kinetic positivity exactly."""
    n=len(species)
    e=[(i,j) for i,j in combinations(range(n),2) if v[species[i]][species[j]]<0]
    if len(e)!=len(allocation):
        raise ValueError('Wrong number of pair vectors')
    if not e:
        return F(0), []
    w=tuple(tuple(F(x) for x in row) for row in allocation)
    if any(len(z)!=n or sum(z)!=0 for z in w):
        raise ValueError('Allocation vectors must be in the COM hyperplane')
    c=[w1[i]-w1[j] for w1,(i,j) in zip(w,e)]
    if any(x<=0 for x in c):
        raise ValueError('Pair coefficient does not have positive magnitude')
    diff=tuple(tuple(z[k]-z[-1] for k in range(n-1)) for z in w)
    k=tuple(tuple(F(1+(i==j)) for j in range(n-1)) for i in range(n-1))
    ok,piv=_psd_exact(k,diff,[F(1)]*len(w))
    if not ok:
        raise ValueError('Non-positive kinetic remainder')
    E=-sum(v[species[i]][species[j]]**2/(2*c1**2) for (i,j),c1 in zip(e,c))
    return E,piv


def optimize(species, v, baseline, nsteps=3200):
    """Projected accelerated gradient on the spectral norm ball, then exact check."""
    n=len(species)
    e=[(i,j) for i,j in combinations(range(n),2) if v[species[i]][species[j]]<0]
    if not e:
        return baseline, None
    P=null_space(np.ones((1,n)))
    dirs=(np.eye(n)[[i for i,j in e]]-np.eye(n)[[j for i,j in e]])@P
    g2=np.array([float(v[species[i]][species[j]])**2 for i,j in e])
    base = dirs.T/np.sqrt(n)
    def project(a):
        u,s,vt=np.linalg.svd(a,full_matrices=False)
        return (u*np.minimum(s,1.))@vt
    def obj(a):
        p=np.einsum('ed,de->e',dirs,a)
        return float(np.sum(g2/(2*p**2))) if np.all(p>0) else np.inf
    X=project(base); Y=X.copy(); best=X
    fbest=fx=obj(X); momentum=1.; step=.01
    for k in range(nsteps):
        pr=np.einsum('ed,de->e',dirs,Y)
        if np.min(pr)<=0:
            Y=X
            pr=np.einsum('ed,de->e',dirs,Y)
            momentum=1.
        f=obj(Y)
        grad=-dirs.T*(g2/pr**3)[None,:]
        for l in range(24):
            Z=project(Y-step*grad)
            z=Z-Y
            fz=obj(Z)
            if fz<=f+np.sum(grad*z)+np.sum(z*z)/(2*step)+1e-11:
                break
            step*=.5
        else:
            break
        if fz<fbest:
            fbest,best=fz,Z.copy()
        q=(1+np.sqrt(1+4*momentum**2))/2
        if np.sum((Y-Z)*(Z-X))>0 or fz>fx+1e-10:
            q=1.
        Y=Z + ((momentum-1)/q*(Z-X) if q>1 else 0.)
        if k>100 and np.linalg.norm(Z-X)<2e-10 and abs(fz-fx)<1e-10:
            break
        X,fx,momentum=Z,fz,q
        step=min(.05,step*1.02)
    B=(P@best).T
    for shrink in (0.99999999,.999999,.9999):
        vec=[]
        for z in B:
            row=tuple(F(round(t*shrink*10**11),10**11) for t in z[:-1])
            vec.append((*row,-sum(row)))
        try:
            E,piv=certificate(species,v,vec)
        except ValueError:
            continue
        if E<=baseline:
            return baseline,None
        return E,{'method':'spectator-tilted-rank-one-rational-LDL',
                  'allocation_vectors':[list(map(str,z)) for z in vec],
                  'pair_indices':[list(p) for p in e],
                  'exact_LDL_pivots':list(map(str,piv)),
                  'float_objective':-fbest,'iterations':k+1}
    return baseline,None


def _ritz(job):
    name,eta,c,seed,sizes,gfloat=job
    row=run_case(expand(c),[1.,1.,1.],np.asarray(gfloat),seed=seed,sizes=sizes,
                 trial_batch=28,optimized_topologies=5)
    return {'candidate':name,'eta':eta,'counts':c,'seed':seed,
            'upper_raw':row['best_dilated_upper'],'basis_ladder':row['basis_ladder']}


def _combine(case,trials,s):
    name,eta=case['candidate'],case['eta']
    m=(F(1),)*3
    charges,v,_,fragments,canonical,_=_prepare(name,eta,m)
    old_f={tuple(a['counts']):a for a in case['fragments']}
    prev_rep={canonical(c):F(old_f[c]['energy_lower_exact']) for c in fragments}
    opt={}
    for c in sorted(prev_rep,key=lambda c:(sum(c),c)):
        opt[c]=optimize(expand(c),v,prev_rep[c],s) if sum(c)>=3 else (prev_rep[c],None)
    table={}
    for c in fragments:
        f=old_f[c]
        prev=F(f['energy_lower_exact'])
        L,cert=opt[canonical(c)]
        assert L>=prev
        u=float(f['energy_upper'])
        refined=trials.get((name,canonical(c)),[])
        if refined:
            e=min(a['upper_raw'] for a in refined)
            pad=1e-8*max(1.,abs(e))
            u=min(u,e+pad)
        comps=_attraction_components(expand(c),v)
        if len(comps)>1 and sum(c)>2:
            oldL=L
            L=max(L,sum(table[z]['lo'] for z in comps))
            if L>oldL:
                cert={'method':'attraction-components-sum','component_counts':comps,'component_labels':list(map(label,comps))}
            u=min(u,sum(table[z]['hi'] for z in comps))
        child=partitions(c)
        breakup_low=min((sum(table[z]['lo'] for z in p) for p in child),default=None)
        breakup_hi=min((sum(table[z]['hi'] for z in p) for p in child),default=None)
        if breakup_hi is not None:
            u=min(u,breakup_hi)
        assert float(L)<=u+2e-10, (name,c,L,u)
        frag={'label':f['label'],'counts':c,'charge':f['charge'],'species_representative':canonical(c),
              'energy_lower':float(L),'energy_lower_exact':str(L),'energy_upper':u,
              'stage2_energy_lower':float(prev),'stage2_energy_upper':f['energy_upper'],
              'certificate':cert or {'method':'retained_prior_certificate'},
              'breakup_lower':float(breakup_low) if breakup_low is not None else None,
              'breakup_upper':breakup_hi,
              'isolated_fragment_bound_certified':bool(breakup_low is not None and u<float(breakup_low)),
              'trial_count':len(refined)}
        table[c]={'lo':L,'hi':u,'fragment':frag}
    out=[]
    for p in case['partitions']:
        counts=tuple(map(tuple,p['counts']))
        lo=sum(table[c]['lo'] for c in counts)
        hi=sum(table[c]['hi'] for c in counts)
        assert lo>=F(p['lower_exact']) and hi<=p['upper']+2e-10
        out.append(dict(parts=p['parts'],counts=counts,route='+'.join(map(str,sorted(map(sum,counts),reverse=True))),
                   has_charged_fragments=p['has_charged_fragments'],lower=float(lo),lower_exact=str(lo),
                   upper=hi,stage2_lower=p['lower'],stage2_upper=p['upper']))
    assert len(out)==65==len(partitions(FULL))
    routes={}
    for route in sorted({r['route'] for r in out}):
        rr=[r for r in out if r['route']==route]
        floor=min(rr,key=lambda x:F(x['lower_exact']))
        ceiling=min(rr,key=lambda x:x['upper'])
        routes[route]={'lower':floor['lower'],'upper':ceiling['upper'],
                       'lower_parts':floor['parts'],'upper_parts':ceiling['parts'],'spread':ceiling['upper']-floor['lower']}
    floor=min(out,key=lambda x:F(x['lower_exact']))
    ceiling=min(out,key=lambda x:x['upper'])
    neutral=min((r for r in out if not r['has_charged_fragments']),key=lambda x:x['upper'])
    charged=min((r for r in out if r['has_charged_fragments']),key=lambda x:x['upper'])
    return {'candidate':name,'eta':eta,'partitions':out,'fragments':[v['fragment'] for v in table.values()],
            'routes':routes,'threshold_lower':floor['lower'],'threshold_lower_exact':floor['lower_exact'],
            'threshold_lower_parts':floor['parts'],'threshold_upper':ceiling['upper'],'threshold_upper_parts':ceiling['parts'],
            'lowest_neutral_upper':neutral['upper'],'lowest_charged_upper':charged['upper'],
            'lowest_charged_upper_parts':charged['parts']}


def _ritz_jobs(old,budget,sizes):
    jobs=[]
    for case in old['cases']:
        name,eta=case['candidate'],case['eta']
        m=(F(1),)*3
        _,v,_,_,canonical,_=_prepare(name,eta,m)
        seen=set(); fr={tuple(a['counts']):a for a in case['fragments']}
        for family in ((1,5),(2,4),(3,3)):
            ranked=sorted((r for r in case['partitions'] if tuple(sorted(map(sum,r['counts'])))==family),
                          key=lambda r:(r['upper'],r['lower']))
            added=0
            for p in ranked:
                for cc in p['counts']:
                    c=canonical(tuple(cc))
                    if len(_attraction_components(expand(c),v))>1 or c in seen or sum(c)<3:
                        continue
                    seen.add(c)
                    # Different seed from stage II; use a nested basis ladder.
                    jobs.append((name,eta,c,4189,sizes,case['v_species']))
                    added+=1
                if added>=budget:
                    break
    return jobs


def _dmc_fragment(job):
    from .stage2_dmc import Trial, _center
    case,c,dt,seed=job
    n=sum(c); population=576
    rng=np.random.default_rng(seed)
    trial=Trial(expand(c),np.asarray(case['v_species']),a=.20,b=.5)
    x=_center(rng.normal(scale=.85,size=(population,n,3)))
    l,drift,e=trial(x)
    lw=np.zeros(population)
    diag,radius=[],[]
    decor=8
    steps_burn=int(10./dt)//decor*decor
    steps_prod=int(18./dt)//decor*decor
    accepted=0
    e_ref=float(e.mean())
    for t in range(steps_burn+steps_prod):
        y=x+dt*drift+np.sqrt(dt)*_center(rng.standard_normal(x.shape))
        ly,dy,ey=trial(y)
        fwd=y-x-dt*drift
        bwd=x-y-dt*dy
        acc=np.log(rng.random(population))<2*(ly-l)+(
            np.sum(fwd*fwd,axis=(1,2))-np.sum(bwd*bwd,axis=(1,2)))/(2*dt)
        accepted+=int(acc.sum())
        en=np.where(acc,ey,e)
        lw+=dt*(e_ref-(e+en)/2)
        e=en
        x[acc],l[acc],drift[acc]=y[acc],ly[acc],dy[acc]
        if (t+1)%decor==0:
            w=np.exp(lw-lw.max())
            prob=w/w.sum()
            e_ref=float(prob@e)
            if t>=steps_burn:
                diag.append(e_ref)
                radius.append(float(prob@np.sqrt(np.mean(np.sum(x*x,axis=-1),axis=-1))))
            p=rng.permutation(population)
            z=p[np.minimum(np.searchsorted(np.cumsum(prob[p]),
                         (np.arange(population)+rng.random())/population),population-1)]
            x,l,drift,e=x[z],l[z],drift[z],e[z]
            lw.fill(0.)
    block=np.asarray([np.mean(b) for b in np.array_split(diag,10)])
    return {'candidate':case['candidate'],'counts':c,'label':label(c),'seed':seed,'dt':dt,
            'population':population,'burn_time':steps_burn*dt,'sample_time':steps_prod*dt,
            'energy_mixed':float(block.mean()),'naive_block_stderr':float(block.std(ddof=1)/np.sqrt(len(block))),
            'block_energy_means':block.tolist(),'rms_radius_mixed':float(np.mean(radius)),
            'rms_radius_mixed_end':float(np.mean(radius[-len(radius)//10:])),
            'acceptance':accepted/(population*(steps_burn+steps_prod))}


def _dmc_jobs(old):
    return [(case,c,dt,97531+i)
            for case in old['cases'] if case['candidate'] in ('I_rank1_matched','II_rank2_eta_1')
            for c in (((2,2,1),(1,2,1)) if case['eta'] is None else ((1,2,2),(2,1,1)))
            for i,dt in enumerate((.0125,.00625,.003125))]


def _run_dmc(root,old,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res=[]
        for r in pool.map(_dmc_fragment,_dmc_jobs(old)):
            res.append(r)
            print('DMC',r['candidate'],r['label'],r['dt'],r['energy_mixed'],flush=True)
    (root/DMC).write_text(json.dumps({
        'method':'Independent positive importance-sampled DMC using previous positive Coulomb-cusp trial; mixed-estimator energy.',
        'selection':'Most competitive charged 5+1 and 4+2 representatives for rank I and rank II eta=1.',
        'warning':'Not eigenvalue bounds. Finite projection time, population error, time-step/seed confounding and metastable diffusion are not excluded. Compare radius drift before assigning a charged fragment a discrete energy.',
        'results':res},indent=2,allow_nan=False)+'\n')
    return res


def run(root,workers,nsteps,budget,sizes,*,reuse_trials=False,dmc=False):
    root=Path(root)
    old=json.loads((root/PRIOR).read_text())
    jobs=_ritz_jobs(old,budget,sizes) if budget else []
    result=[]
    if reuse_trials:
        result=json.loads((root/RAW).read_text())['trials']
        expected={(a[0],tuple(a[2]),a[3]) for a in jobs}
        assert {(a['candidate'],tuple(a['counts']),a['seed']) for a in result}==expected
        assert all(a['basis_ladder'][-1]['basis_size']==sizes[-1] for a in result)
    elif jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for r in pool.map(_ritz,jobs):
                result.append(r)
                print('Ritz',r['candidate'],label(r['counts']),r['upper_raw'],flush=True)
    files=root/RAW
    if result and not reuse_trials:
        files.parent.mkdir(parents=True,exist_ok=True)
        files.write_text(json.dumps({'trials':result},indent=2,allow_nan=False)+'\n')
    trials={}
    for r in result:
        trials.setdefault((r['candidate'],tuple(r['counts'])),[]).append(r)
    hexamers=json.loads((root/HEXAMER).read_text())['cases']
    if dmc:
        _run_dmc(root,old,workers)
    cases=[]
    for case in old['cases']:
        t=monotonic()
        a=_combine(case,trials,nsteps)
        upper=min(min(row['final_energy_upper'],row['best_dilated_upper']) for row in hexamers
                  if row['candidate']==case['candidate'] and row['masses_by_species']==[1.,1.,1.])
        upper+=1e-8*max(1.,abs(upper))
        a.update(hexamer_stage2_upper=upper, rigorous_stability_certified=upper<a['threshold_lower'],
                 gap_lower_proven=a['threshold_lower']-upper,
                 numerical_margin_to_threshold_upper=a['threshold_upper']-upper)
        cases.append(a)
        print(a['candidate'],a['threshold_lower'],a['threshold_upper'],round(monotonic()-t,2),flush=True)
    out={'units':old['units'],
         'interpretation':'Rigid lower certificate from exact rational inequalities. Upper estimates from variational trials with explicit roundoff pad or proper fragment breakup; never invert upper/lower implications.',
         'kinetic':'Each pair takes T_ij=(w_ij·p)^2/2 with w_i-w_j>0, spectator momenta shift the relative conjugate momentum. The leftover form is certified by LDL in p_total=0. Repulsions may be dropped only for the lower bound.',
         'basis_sizes':sizes,'trials_per_target_family':budget,
         'case_source':PRIOR.as_posix(),'trial_source':RAW.as_posix() if result else None,
         'hexamer_source':HEXAMER.as_posix(), 'dmc_source':DMC.as_posix() if (root/DMC).is_file() else None,'cases':cases}
    (root/RESULT).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--nsteps',type=int,default=3200)
    p.add_argument('--budget',type=int,default=1)
    p.add_argument('--sizes',type=int,nargs='+',default=[72,144,208])
    p.add_argument('--reuse-trials',action='store_true')
    p.add_argument('--dmc',action='store_true')
    a=p.parse_args()
    run(a.root,a.workers,a.nsteps,a.budget,tuple(a.sizes),reuse_trials=a.reuse_trials,dmc=a.dmc)

if __name__=='__main__':
    main()
