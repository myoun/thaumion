"""Free-space n+n+n Coulomb cluster scaling and mixed structural diagnostics."""
from __future__ import annotations

import argparse
import ctypes
import functools
import hashlib
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .stage2_svm import CASES, couplings

C_SRC=r"""
#include <math.h>
#include <stddef.h>
void guide(const int p, const int n, const double *x, const double *g, const double b,
           const double beta, const double soft, double *logs, double *F, double *E) {
  for(int w=0;w<p;++w) {
    const double *z=x+(size_t)w*n*3; double *f=F+(size_t)w*n*3;
    double r2=0.; for(int i=0;i<3*n;++i) r2+=z[i]*z[i];
    const double r=sqrt(r2+soft*soft), alpha=beta/r;
    double u=-beta*r, h=.5*alpha*(3.*(n-1)-r2/(r*r));
    for(int i=0;i<3*n;++i) f[i]=-alpha*z[i];
    for(int i=0;i<n;++i) for(int j=i+1;j<n;++j) {
      const double dx=z[3*i]-z[3*j], dy=z[3*i+1]-z[3*j+1], dz=z[3*i+2]-z[3*j+2];
      const double rr=sqrt(dx*dx+dy*dy+dz*dz);
      const double d=1.+b*rr, inv=1./d, v=g[i*n+j];
      const double fac=.5*v*inv*inv/fmax(rr,1e-30);
      u+=.5*v*rr*inv;
      h+=v*b*((1.+inv)*inv+inv*inv*inv);
      f[3*i]+=fac*dx; f[3*i+1]+=fac*dy; f[3*i+2]+=fac*dz;
      f[3*j]-=fac*dx; f[3*j+1]-=fac*dy; f[3*j+2]-=fac*dz;
    }
    for(int i=0;i<3*n;++i) h-=.5*f[i]*f[i];
    E[w]=h; logs[w]=u;
  }
}
"""


@functools.lru_cache(maxsize=1)
def _compiled_kernel():
    digest=hashlib.sha256(C_SRC.encode()).hexdigest()[:14]
    so=Path(tempfile.gettempdir())/f'thaumion-stage3-{digest}.so'
    if not so.exists():
        with tempfile.TemporaryDirectory(prefix='stage3-build-') as name:
            c=Path(name)/'guide.c'
            c.write_text(C_SRC)
            dst=Path(name)/'guide.so'
            try:
                subprocess.run(['cc','-O3','-fPIC','-shared',str(c),'-o',str(dst),'-lm'],
                               capture_output=True, check=True)
                dst.replace(so)
            except (OSError, subprocess.CalledProcessError):
                return None
    lib=ctypes.CDLL(str(so))
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    function=lib.guide
    function.restype=None
    function.argtypes=(ctypes.c_int,ctypes.c_int,ptr,ptr,ctypes.c_double,ctypes.c_double,
                       ctypes.c_double,ptr,ptr,ptr)
    return function


def center(x):
    return x-x.mean(axis=1,keepdims=True)


class Guide:
    def __init__(self,species,interactions,b=.50, confinement=.30, backend='auto'):
        self.species=np.array(species)
        self.n=len(species)
        self.g=np.ascontiguousarray(interactions[self.species[:,None],self.species[None,:]],dtype=float)
        self.i,self.j=np.triu_indices(self.n,1)
        self.incidence=np.zeros((self.n,len(self.i)))
        self.incidence[self.i,np.arange(len(self.i))]=1
        self.incidence[self.j,np.arange(len(self.i))]=-1
        self.b=b
        self.beta=confinement*np.sqrt(self.n)
        self.soft=1.5*np.sqrt(self.n)
        self.kernel=None if backend=='numpy' else _compiled_kernel()
    def __call__(self,x):
        if self.kernel is not None:
            x=np.ascontiguousarray(x,dtype=float)
            p=len(x)
            out=np.empty(p); f=np.empty_like(x); e=np.empty(p)
            self.kernel(p,self.n,x,self.g,self.b,self.beta,self.soft,out,f,e)
            return out,f,e
        rad2=np.sum(x*x,axis=(1,2))
        big=np.sqrt(rad2+self.soft**2)
        alpha=self.beta/big
        d=x[:,self.i]-x[:,self.j]
        r=np.linalg.norm(d,axis=-1)
        inv=1/(1+self.b*r)
        v=self.g[self.i,self.j]
        drift=(
            self.incidence@((.5*v*inv**2/np.maximum(1e-30,r))[...,None]*d)-alpha[:,None,None]*x)
        log=(.5*v*r*inv).sum(axis=1)-self.beta*big
        e=(v*self.b*((1+inv)*inv+inv**3)).sum(axis=1)
        e+=.5*alpha*(3*(self.n-1)-rad2/big**2)-.5*(drift*drift).sum(axis=(1,2))
        return log,drift,e


def _hist(x,edges):
    h=np.histogram(x,bins=edges)[0]
    return h.astype(np.int64)


def _structure_init(n):
    pairs=list(itertools.combinations(range(n),2))
    ii,jj=np.array(pairs).T
    ps=np.array([''.join(sorted(('ABC'[i%3],'ABC'[j%3]))) for i,j in pairs])
    m=n//3
    if m<=4:
        perms=np.array(list(itertools.permutations(range(m))))
        bb=np.repeat(perms,len(perms),axis=0)
        cc=np.tile(perms,(len(perms),1))
    else:
        bb=cc=None
    return dict(
        ii=ii,jj=jj, species_pair=ps,
        bb=bb,cc=cc,
        radial_edges=np.linspace(0,12,121),pair_edges=np.linspace(0,24,161),
        radial=np.zeros((3,120),dtype=np.int64),
        pair={k:np.zeros(160,dtype=np.int64) for k in sorted(set(ps))},
        pair_count=dict.fromkeys(sorted(set(ps)),0),
        nsamples=0,match_in=[],match_inter=[],match_random=[],match_in_edges=np.linspace(0,12,121),
        match_inter_edges=np.linspace(0,24,161),
        match_in_h=np.zeros(120,dtype=np.int64),match_random_h=np.zeros(120,dtype=np.int64),
        match_inter_h=np.zeros(160,dtype=np.int64),outside_all=[])


def _record(x,s,rng):
    n=x.shape[1]; m=n//3
    sr=np.linalg.norm(x,axis=-1)
    pd=np.linalg.norm(x[:,s['ii']]-x[:,s['jj']],axis=-1)
    for j in range(3):
        s['radial'][j]+=_hist(sr[:,j::3],s['radial_edges'])
    for typ,h in s['pair'].items():
        field=pd[:,s['species_pair']==typ]
        h+=_hist(field,s['pair_edges'])
        s['pair_count'][typ]+=int(field.size)
    s['nsamples']+=len(x)
    if s['bb'] is not None:
        A=x[:,::3]; B=x[:,1::3]; C=x[:,2::3]
        if m>1:
            cidx=rng.permutation(m); bidx=rng.permutation(m)
        else:
            cidx=bidx=np.arange(m)
        a=np.arange(m); pp=np.arange(len(x))[:,None]
        ab=np.sum((A[:,:,None]-B[:,None])**2,axis=-1)
        ac=np.sum((A[:,:,None]-C[:,None])**2,axis=-1)
        bc=np.sum((B[:,:,None]-C[:,None])**2,axis=-1)
        bb,cc=s['bb'],s['cc']
        choices=np.argmin((ab[:,a[None],bb]+ac[:,a[None],cc]+bc[:,bb,cc]).sum(axis=-1),axis=-1)
        b=bb[choices]; c=cc[choices]
        u=(ab[pp,a,b]+ac[pp,a,c]+bc[pp,b,c])/3
        v=(ab[:,a,bidx]+ac[:,a,cidx]+bc[:,bidx,cidx])/3
        u=np.sqrt(u); v=np.sqrt(v)
        s['match_in'].append(float(np.mean(u)))
        s['match_random'].append(float(np.mean(v)))
        s['match_in_h']+=_hist(u,s['match_in_edges'])
        s['match_random_h']+=_hist(v,s['match_in_edges'])
        if m>1:
            cent=(A+B[pp,b]+C[pp,c])/3
            i,j=np.triu_indices(m,1)
            dist=np.linalg.norm(cent[:,i]-cent[:,j],axis=-1)
            s['match_inter'].append(float(np.mean(dist)))
            s['match_inter_h']+=_hist(dist,s['match_inter_edges'])


def _structure_finish(s,n):
    total=s['nsamples']; m=n//3
    def hist(h,edges,denominator):
        return {'edges':edges.tolist(),'counts':h.tolist(),
                'normalization_count':int(denominator),
                'outside_bin_fraction':float(max(0.,1.-h.sum()/denominator)) if denominator else None}
    return dict(
        sampled_configurations=total,
        mixed_estimator=True,
        species_com_radius={k:hist(h,s['radial_edges'],total*m) for k,h in zip('ABC',s['radial'])},
        species_pair_distance={k:hist(h,s['pair_edges'],s['pair_count'][k]) for k,h in s['pair'].items()},
        minimum_cost_trimer_matching=None if s['bb'] is None else dict(
            objective='unlabeled assignment of A, B, C to minimize sum within-triplet squared pair distances; exact permutation search',
            mean_within_triplet_pair_rms=float(np.mean(s['match_in'])),
            mean_random_within_triplet_pair_rms=float(np.mean(s['match_random'])),
            mean_between_centroid_distance=float(np.mean(s['match_inter'])) if s['match_inter'] else None,
            within_triplet_pair_rms=hist(s['match_in_h'],s['match_in_edges'],total*m),
            random_within_triplet_pair_rms=hist(s['match_random_h'],s['match_in_edges'],total*m),
            between_triplet_centroid_distance=hist(s['match_inter_h'],s['match_inter_edges'],total*m*(m-1)//2)))


def _block(x):
    return [float(np.mean(j)) for j in np.array_split(np.array(x),10) if len(j)]


def simulate(cfg):
    label=str(cfg['candidate']); n=int(cfg['n']); dt=cfg['dt']; pop=cfg['walkers']
    eta=float(label.split('_')[-1]) if label.startswith('II') else 1.
    guide=Guide((0,1,2)*(n//3),couplings(label,eta),confinement=cfg.get('guide',.30))
    rng=np.random.default_rng(cfg['seed'])
    stat_rng=np.random.default_rng(cfg['seed']+84527)
    initial=cfg['initial']
    x=rng.normal(scale=.70 if initial=='compact' else .48,size=(pop,n,3))
    if initial=='separated':
        k=n//3
        angles=2*np.pi*np.arange(k)/k
        if k>1:
            ring=2*np.stack((np.cos(angles),np.sin(angles),np.zeros(k)),axis=-1)
            x+=np.repeat(ring,3,axis=0)[None]
    x=center(x)
    ll,f,e=guide(x)
    sq=np.sqrt(dt)
    effective_min=float(pop)
    accept=0; blocks_growth=[]; blocks_local=[]; radii=[]; radius2=[]; maxrad=[]; ancestry=[]
    log_weight=np.zeros(pop)
    stride=max(2,round(.08/dt))
    burn=round(cfg['burn']/dt/stride)*stride
    keep=round(cfg['sample']/dt/stride)*stride
    structure=_structure_init(n) if cfg.get('structural',False) else None
    stat_period=max(1,round(.64/(stride*dt)))
    e_ref=float(e.mean())
    ancestors=np.arange(pop)
    for t in range(burn+keep):
        y=x+dt*f+sq*center(rng.standard_normal(x.shape))
        yl,yf,ye=guide(y)
        d=y-x
        # Log MH ratio after cancelling identical |y-x|²/(2 dt) terms.
        log_alpha=2*(yl-ll)-np.sum(d*(f+yf),axis=(1,2))+.5*dt*(np.sum(f*f,axis=(1,2))-np.sum(yf*yf,axis=(1,2)))
        use=np.log(rng.random(pop))<log_alpha
        accept+=int(use.sum())
        en=np.where(use,ye,e)
        log_weight-=dt*((e+en)/2-e_ref)
        e=en
        x[use],ll[use],f[use]=y[use],yl[use],yf[use]
        if (t+1)%stride:
            continue
        biggest=float(log_weight.max())
        w=np.exp(log_weight-biggest)
        denom=w.sum()
        prob=w/denom
        cur=float(prob@e)
        eff=1/float(prob@prob)
        if t>=burn:
            effective_min=min(effective_min,eff)
            blocks_growth.append(e_ref-(biggest+np.log(denom/pop))/(dt*stride))
            blocks_local.append(cur)
            r2=(x*x).sum(axis=-1)
            radii.append(float(prob@np.sqrt(np.mean(r2,axis=-1))))
            radius2.append(float(prob@np.mean(r2,axis=-1)))
            maxrad.append(float(prob@np.sqrt(np.max(r2,axis=-1))))
            if structure is not None and (t//stride)%stat_period==0:
                draws=stat_rng.choice(pop,size=min(pop,56),p=prob)
                _record(x[draws],structure,stat_rng)
            if (t+1-burn)%(stride*max(1,keep//stride//10))==0:
                ancestry.append(int(np.unique(ancestors).size))
                ancestors=np.arange(pop)
        order=rng.permutation(pop)
        selected=order[np.minimum(np.searchsorted(np.cumsum(prob[order]),(np.arange(pop)+rng.random())/pop),pop-1)]
        x,ll,f,e,ancestors=x[selected],ll[selected],f[selected],e[selected],ancestors[selected]
        log_weight.fill(0.)
        e_ref=cur
    be=_block(blocks_local)
    variance=np.std(be,ddof=1)/np.sqrt(len(be)) if len(be)>1 else None
    result=dict(cfg, actual_burn=burn*dt,actual_sample=keep*dt,resampling_interval=stride*dt,
                estimator="importance-sampled DMC, mixed except growth energy",
                energy_mixed=float(np.mean(blocks_local)),energy_growth=float(np.mean(blocks_growth)),
                energy_per_particle=float(np.mean(blocks_local))/n,energy_block_means=be,
                block_stderr=float(variance) if variance is not None else None,
                rms_radius_mixed=float(np.sqrt(np.mean(radius2))),
                mean_config_radius_mixed=float(np.mean(radii)),radius_block_means=_block(radius2),
                mean_outer_particle_radius_mixed=float(np.mean(maxrad)),
                min_effective_walkers=effective_min,min_surviving_genealogies=min(ancestry) if ancestry else None,
                drift_acceptance=accept/(pop*(burn+keep)),backend='C' if guide.kernel else 'numpy')
    if structure is not None:
        result['structure']=_structure_finish(structure,n)
    return result


def analytic_checks():
    gg=couplings('I_rank1_matched')
    rng=np.random.default_rng(82)
    x=center(rng.normal(size=(23,3,3)))
    a=Guide((0,1,2),gg)
    b=Guide((0,1,2),gg,backend='numpy')
    np.testing.assert_allclose(a(x)[2],b(x)[2],rtol=1e-12,atol=1e-12)
    for k in range(2):
        np.testing.assert_allclose(a(x)[k],b(x)[k],rtol=1e-12,atol=1e-12)
    atom=Guide((0,1),gg,b=0.,confinement=0.)
    atom_x=center(rng.normal(size=(32,2,3)))
    err=float(np.max(abs(atom(atom_x)[2]+2.25)))
    assert err<1e-13
    return dict(exact_dimer_energy=-2.25,max_local_energy_error=err,
                backend_comparison='C versus NumPy logs/drifts/local energies')


def jobs(profile='main'):
    labels=tuple(x[0] for x in CASES)
    def case(label,n,dt,pop,seed,initial,burn,sample,kind,guide=.30,structural=False):
        return dict(candidate=label,n=n,dt=dt,walkers=pop,seed=seed,initial=initial,
                    burn=burn,sample=sample,kind=kind,guide=guide,structural=structural)
    if profile=='smoke':
        return [case(labels[0],3,.02,64,31,'compact',.6,1.6,'smoke',structural=True)]
    ans=[]
    for n in (3,6,9,12):
        for label in labels:
            # Two independent same-configuration seeds at the selected dt and population.
            ans.extend([case(label,n,.01,512,s,'compact',12.,24.,'reference',structural=True)
                       for s in (23071,39119)])
    for n in (3,6,9,12):
        for label in labels:
            ans.append(case(label,n,.02,512,23071,'compact',12.,24.,'time_coarse'))
            if n in (3,12) or label in (labels[0],labels[3]):
                ans.append(case(label,n,.005,512,23071,'compact',12.,24.,'time_fine',structural=True))
    for n in (6,12):
        for label in labels:
            ans.append(case(label,n,.01,1024,23071,'compact',12.,24.,'population'))
            ans.append(case(label,n,.01,512,23071,'separated',18.,24.,'initial'))
            if n==12:
                ans.append(case(label,n,.01,512,23071,'separated',18.,24.,'diffuse_guide',guide=.14,structural=True))
    if profile=='extended':
        for n in (18,24):
            for label in ('II_rank2_eta_0.5','II_rank2_eta_1'):
                settings=[('reference',.01,512,23071,'compact',14.,.30),
                          ('reference',.01,512,39119,'compact',14.,.30),
                          ('time_fine',.005,512,23071,'compact',14.,.30),
                          ('population',.01,1024,23071,'compact',14.,.30),
                          ('diffuse_guide',.01,768,23071,'separated',20.,.14)]
                ans.extend(case(label,n,dt,pop,seed,start,burn,24.,kind,guide=guid,
                                structural=(kind=='reference'))
                           for kind,dt,pop,seed,start,burn,guid in settings)
    return ans


def _summaries(rows):
    groups={}
    for a in rows:
        groups.setdefault((a['candidate'],a['n']),[]).append(a)
    bykey={}
    for (label,n),cases in sorted(groups.items()):
        ref=[a for a in cases if a['kind']=='reference'] or cases
        er=float(np.mean([a['energy_mixed'] for a in ref]))
        other=[abs(a['energy_mixed']-er) for a in cases if a['kind']!='reference']
        sample=[a['energy_mixed'] for a in ref]
        st=[a['block_stderr'] for a in ref if a['block_stderr'] is not None]
        spread=max(other+[max(sample)-min(sample)]+st)
        out=dict(candidate=label,n=n,energy_mixed=er,energy_per_particle=er/n,
                 rms_radius_mixed=float(np.sqrt(np.mean([a['rms_radius_mixed']**2 for a in ref]))),
                 energy_envelope=spread,reference_seed_count=len(ref),
                 min_walker_fraction=min(a['min_effective_walkers']/a['walkers'] for a in cases),
                 relative_empirical_energy_envelope=float(spread/max(abs(er),1e-30)),
                 checks={a['kind']:[] for a in cases},
                 estimators='energy and radii are mixed finite-projection estimates, not spectral bounds')
        for a in cases:
            out['checks'][a['kind']].append(dict(energy=a['energy_mixed'],radius=a['rms_radius_mixed'],seed=a['seed'],
                                                 min_effective_walkers=a['min_effective_walkers'],
                                                 drift_acceptance=a['drift_acceptance']))
        bykey[(label,n)]=out
    for (label,n),a in bykey.items():
        if n>3 and (label,n-3) in bykey and (label,3) in bykey:
            b=bykey[(label,n-3)]; c=bykey[(label,3)]
            a['add_neutral_trimer_energy']=b['energy_mixed']+c['energy_mixed']-a['energy_mixed']
            a['add_trimer_combined_empirical_envelope']=a['energy_envelope']+b['energy_envelope']+c['energy_envelope']
    for (label,n),a in bykey.items():
        if n>12:
            a['scope']='exploratory extension; no triplet matching above N=12'
            if (label,n-6) in bykey and (label,3) in bykey:
                b=bykey[(label,n-6)]
                c=bykey[(label,3)]
                a['add_two_neutral_trimer_energy']=b['energy_mixed']+2*c['energy_mixed']-a['energy_mixed']
                a['add_two_trimer_combined_empirical_envelope']=a['energy_envelope']+b['energy_envelope']+2*c['energy_envelope']
    return list(bykey.values())


def _write(path,d):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def _structural_summary(hist):
    groups={}
    for x in hist:
        z=x['minimum_cost_trimer_matching']
        if z is not None:
            groups.setdefault((x['candidate'],x['n']),[]).append((x['kind'],z))
    def mean_and_range(rows,key):
        a=[z[key] for _,z in rows if z[key] is not None]
        return dict(mean=float(np.mean(a)),observed_range=[min(a),max(a)]) if a else None
    def probability(rows,key):
        counts=np.sum([z[key]['counts'] for _,z in rows],axis=0)
        return counts/max(1.,counts.sum())
    answers=[]
    for (label,n),rows in sorted(groups.items()):
        cur=[r for r in rows if r[0]=='reference'] or rows
        refall=groups.get((label,3))
        if not refall:
            continue
        ref=[r for r in refall if r[0]=='reference'] or refall
        k='within_triplet_pair_rms'
        p=probability(cur,k)
        q=probability(ref,k)
        random=probability(cur,'random_within_triplet_pair_rms')
        answers.append(dict(
            candidate=label,n=n,
            matched_triplet_size=mean_and_range(cur,'mean_within_triplet_pair_rms'),
            matched_triplet_size_control_range=mean_and_range(rows,'mean_within_triplet_pair_rms'),
            same_configuration_random_assignment_size=mean_and_range(cur,'mean_random_within_triplet_pair_rms'),
            matched_triplet_centroid_distance=mean_and_range(cur,'mean_between_centroid_distance'),
            matched_vs_isolated_radial_histogram_overlap=float(np.sum(np.sqrt(p*q))),
            random_vs_isolated_radial_histogram_overlap=float(np.sum(np.sqrt(random*q))),
            overlap_warning='Bhattacharyya coefficient of one-dimensional mixed within-triplet RMS histogram, not wavefunction overlap'))
    return answers


def collect(rows,out,total):
    scaled=_summaries(rows)
    scalings=[]
    for label in sorted({a['candidate'] for a in scaled}):
        v=[x for x in scaled if x['candidate']==label and x['energy_mixed']<0]
        if len(v)>=3:
            main=[z for z in v if z['n']<=12]
            n=np.array([x['n'] for x in v]); y=np.array([-x['energy_mixed'] for x in v])
            gamma=float(np.polyfit(np.log(n),np.log(y),1)[0])
            g2=float(np.polyfit(np.log(n[1:]),np.log(y[1:]),1)[0]) if len(v)>3 else None
            rad=np.array([x['rms_radius_mixed'] for x in v])
            g_r=float(np.polyfit(np.log(n),np.log(rad),1)[0])
            scalings.append(dict(candidate=label,N=n.tolist(),energy_power_gamma=gamma,
                                 omit_N3_gamma=g2,radius_power=g_r,
                                 gamma_Nle12=float(np.polyfit(np.log([z['n'] for z in main]),np.log([-z['energy_mixed'] for z in main]),1)[0]) if len(main)>=3 else None,
                                 warning='exploratory finite-range slopes, not extrapolative or asymptotic results'))
    _write(out/'cluster_scaling.json',dict(
       units="length 1/(m0 alpha0), energy m0 alpha0^2; equal species masses m0; strongest unlike coefficient -3",
       hamiltonian="Full three-component unconfined pairwise Coulomb NR model, free space, COM removed.",
       method="Positive Coulomb-cusp guide, unconfined exact potential, MH-corrected Gaussian drift, systematic resampling; discrete-time finite-population DMC.",
       caution="Guide radial exponential is importance sampling, not a potential. No fixed fermion nodes, no rigorous energy or fragmentation bounds, no bulk inference.",
       progress=dict(completed=len(rows),planned=total,
                     primary_N_at_most_12=sum(r['n']<=12 for r in rows),
                     exploratory_N_above_12=sum(r['n']>12 for r in rows)),
       analytic_checks=analytic_checks(),
       scaling=scaled,finite_range_power_fits=scalings,
       energy_uncertainty='Empirical envelope: max absolute cross-control shift, reference seed spread, and naive within-run block stderr. Not a confidence interval, not based on independence of consecutive blocks.',
       raw_file='cluster_dmc_raw.json'))
    hist=[dict({k:a[k] for k in ('candidate','n','seed','kind','dt','walkers','initial','guide')},**a['structure'])
          for a in rows if a.get('structure') is not None]
    _write(out/'structural_correlations.json',dict(
        method="Weighted subsampling of mixed DMC configurations; not a pure-state estimator.",
        warning="An optimized triplet match exists even in a featureless dense cloud. Short internal or long centroid distances alone cannot prove identified persistent trimer molecules.",
        unrestricted_baseline="Each reference energy and matched internal size is compared with isolated same-candidate N=3; random assignments are compared on identical configurations.",
        summary=_structural_summary(hist),datasets=hist))
    _write(out/'cluster_dmc_raw.json',dict(runs=[{k:v for k,v in a.items() if k!='structure'} for a in rows]))


def figures(out,plot):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads((out/'cluster_scaling.json').read_text())
    labels=sorted({x['candidate'] for x in data['scaling']})
    fig,ax=plt.subplots(1,2,figsize=(11,4.6))
    for lab in labels:
        a=sorted([z for z in data['scaling'] if z['candidate']==lab],key=lambda z:z['n'])
        primary=[z for z in a if z['n']<=12]
        extra=[z for z in a if z['n']>12]
        n=[z['n'] for z in primary]
        line=ax[0].errorbar(n,[z['energy_per_particle'] for z in primary],
                           yerr=[z['energy_envelope']/z['n'] for z in primary],
                           marker='o',capsize=3,label=lab.replace('_',' '))
        cr=line.lines[0].get_color()
        ax[1].plot(n,[z['rms_radius_mixed'] for z in primary],'o-',color=cr,label=lab)
        if extra and primary:
            branch=[primary[-1]]+extra
            nn=[z['n'] for z in branch]
            ax[0].errorbar(nn,[z['energy_per_particle'] for z in branch],
                           yerr=[z['energy_envelope']/z['n'] for z in branch],
                           ls=':',marker='^',mfc='white',capsize=3,color=cr)
            ax[1].plot(nn,[z['rms_radius_mixed'] for z in branch],'^:',mfc='white',color=cr)
    ax[0].set(xlabel='Particle number N',ylabel='Mixed energy per particle',title='Free-space energy scaling')
    ax[1].set(xlabel='Particle number N',ylabel='COM RMS radius (mixed)',title='Finite cluster size; dotted = pilot')
    ax[0].legend(fontsize=8)
    for z in ax:
        z.grid(alpha=.3)
    fig.tight_layout()
    plot.mkdir(parents=True,exist_ok=True)
    fig.savefig(plot/'stage3_cluster_scaling.png',dpi=165)
    plt.close(fig)
    struct=json.loads((out/'structural_correlations.json').read_text())
    structure=struct['datasets']
    representatives=('I_rank1_matched','II_rank2_eta_1')
    fig,axs=plt.subplots(len(representatives),2,figsize=(11,7.5),squeeze=False)
    styles={3:':',6:'--',9:'-.',12:'-'}
    for i,lab in enumerate(representatives):
        for n in (3,6,9,12):
            selected=[x for x in structure if x['candidate']==lab and x['n']==n and x['kind']=='reference']
            if not selected:
                continue
            for j, (key,typ) in enumerate((('species_com_radius','A'),('species_pair_distance','BC'))):
                h=[z[key][typ] for z in selected]
                edges=np.asarray(h[0]['edges'])
                denom=sum(z['normalization_count'] for z in h)
                y=np.sum([z['counts'] for z in h],axis=0)/(np.diff(edges)*denom)
                if key=='species_com_radius':
                    y*=np.diff(edges)/((4/3)*np.pi*np.diff(edges**3))*(n/3)
                axs[i,j].plot((edges[1:]+edges[:-1])/2,y,styles[n],label=f'N={n}')
        axs[i,0].set(title=lab.replace('_',' ')+' : A radial number density',ylabel='Mixed number density',
                     xlabel='COM radius',xlim=(0,6))
        axs[i,1].set(title='BC pair separation',ylabel='Mixed probability per unit r',
                     xlabel='Pair distance',xlim=(0,8))
        for ax in axs[i]:
            ax.legend(fontsize=8)
            ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(plot/'stage3_structural_density.png',dpi=165)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for lab in labels:
        matched=[z for z in struct.get('summary',[]) if z['candidate']==lab]
        if not matched:
            continue
        base=next(z for z in matched if z['n']==3)['matched_triplet_size']['mean']
        nn=[z['n'] for z in matched]
        line=axs[0].plot(nn,[z['matched_triplet_size']['mean']/base for z in matched],
                         'o-',label=lab.replace('_',' '))[0]
        cr=line.get_color()
        axs[0].plot(nn,[z['same_configuration_random_assignment_size']['mean']/base for z in matched],
                    '.',ls=':',color=cr)
        axs[1].plot(nn,[z['matched_vs_isolated_radial_histogram_overlap'] for z in matched],
                    'o-',color=cr)
        axs[1].plot(nn,[z['random_vs_isolated_radial_histogram_overlap'] for z in matched],
                    '.',ls=':',color=cr)
    axs[0].set(xlabel='Particle number N',ylabel='Triplet size / isolated size',
               title='Solid: optimized matching; dotted: random')
    axs[1].set(xlabel='Particle number N',ylabel='RMS histogram overlap',
               title='Not wavefunction overlap')
    axs[0].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(plot/'stage3_trimer_geometry.png',dpi=165)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--profile',choices=('smoke','main','extended'),default='main')
    p.add_argument('--output',type=Path,default=Path('results/gauge_comparison/many_body'))
    p.add_argument('--figures',type=Path,default=Path('results/gauge_comparison/figures'))
    p.add_argument('--cache',type=Path,default=Path(tempfile.gettempdir())/'thaumion-stage3-a')
    p.add_argument('--figures-only',action='store_true')
    a=p.parse_args()
    if a.figures_only:
        figures(a.output,a.figures); return
    analytic_checks()
    configs=jobs(a.profile)
    # Preserve reusable computation at per-job resolution.
    digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    cache=a.cache/digest
    cache.mkdir(parents=True,exist_ok=True)
    ids=[hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:20] for x in configs]
    rows=[]; missing=[]
    for c,h in zip(configs,ids):
        f=cache/f'{h}.json'
        if f.exists():
            rows.append(json.loads(f.read_text()))
        else:
            missing.append((f,c))
    if rows:
        collect(sorted(rows,key=lambda x:(x['candidate'],x['n'],x['kind'],x['seed'])),a.output,len(configs))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs={pool.submit(simulate,c):f for f,c in missing}
        for future in as_completed(fs):
            z=future.result()
            _write(fs[future],z)
            rows.append(z)
            print(len(rows),len(configs),z['candidate'],z['n'],z['kind'],z['seed'],
                  z['energy_mixed'],z['rms_radius_mixed'],flush=True)
            if len(rows)%7==0:
                collect(sorted(rows,key=lambda x:(x['candidate'],x['n'],x['kind'],x['seed'])),a.output,len(configs))
    collect(sorted(rows,key=lambda x:(x['candidate'],x['n'],x['kind'],x['seed'])),a.output,len(configs))
    if a.profile!='smoke':
        figures(a.output,a.figures)


if __name__=='__main__':
    main()
