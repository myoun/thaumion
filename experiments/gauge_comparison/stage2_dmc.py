"""Positive trial-function importance-sampled DMC, center-of-mass removed.

Numbers are finite-population, finite-time estimates, not variational or
spectral bounds. Every species/pair channel uses the Stage-II Coulomb Gram.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .stage2_svm import couplings


def _center(x):
    return x-x.mean(axis=1, keepdims=True)


class Trial:
    def __init__(self, species, interactions, a=.22, b=.5):
        self.n=len(species)
        self.i,self.j=np.triu_indices(self.n,1)
        s=np.asarray(species)
        self.g=interactions[s[self.i],s[self.j]]
        self.a,self.b=a,b
        h=np.zeros((self.n,len(self.i)))
        h[self.i,np.arange(len(self.i))]=1
        h[self.j,np.arange(len(self.i))]=-1
        self.incidence=h
    def __call__(self,x):
        d=x[:,self.i,:]-x[:,self.j,:]
        r=np.sqrt(np.einsum('...i,...i->...',d,d))
        z=1+self.b*r
        u=self.g/2*r/z
        grad=(self.g/2/z**2/np.maximum(r,1e-30))[:,:,None]*d
        drift=self.incidence@grad-self.a*x
        # Analytically combine V and singular Laplacian terms via cusp.
        pair=self.g*self.b*((2+self.b*r)/z**2+1/z**3)
        log=u.sum(axis=1)-self.a*np.sum(x*x,axis=(1,2))/2
        energy=pair.sum(axis=1)+1.5*self.a*(self.n-1)-np.sum(drift*drift,axis=(1,2))/2
        return log,drift,energy


def _run(cfg):
    label,n,dt,seed,pop,thermal,duration,initial=cfg
    trial=Trial((0,1,2)*(n//3),couplings(label))
    rng=np.random.default_rng(seed)
    x=rng.normal(scale=.7,size=(pop,n,3))
    if n==6 and initial=='separated':
        x[:,3:,0]+=4
    x=_center(x)
    log,drift,e=trial(x)
    logw=np.zeros(pop)
    accepted=0
    diag, radii, growth, essmin = [], [], [], float(pop)
    burn_steps=int(round(thermal/dt))
    keep_steps=int(round(duration/dt))
    step0=burn_steps//8*8
    e_ref=0.
    for t in range(step0+keep_steps):
        y=x+dt*drift+np.sqrt(dt)*_center(rng.standard_normal(x.shape))
        log_y,drift_y,e_y=trial(y)
        forward=y-x-dt*drift
        backward=x-y-dt*drift_y
        logacc=2*(log_y-log)+(np.sum(forward**2,axis=(1,2))-np.sum(backward**2,axis=(1,2)))/(2*dt)
        use=np.log(rng.random(pop))<logacc
        accepted+=int(use.sum())
        e_next=np.where(use,e_y,e)
        logw-=dt*((e+e_next)/2-e_ref)
        e=e_next
        x[use], log[use], drift[use]=y[use],log_y[use],drift_y[use]
        if (t+1)%8==0:
            w=np.exp(logw-np.max(logw))
            total=w.sum()
            e_est=float(w@e/total)
            growth_est=e_ref-(np.max(logw)+np.log(total/pop))/(8*dt)
            prob=w/total
            essmin=min(essmin,1/(prob@prob))
            if t>=step0:
                diag.append(e_est)
                growth.append(float(growth_est))
                radii.append(float(prob@np.sqrt(np.mean(np.sum(x*x,axis=-1),axis=-1))))
            e_ref=e_est
            # Shuffled systematic resampling, to avoid order-correlated clones.
            perm=rng.permutation(pop)
            merged=perm[np.minimum(np.searchsorted(np.cumsum(prob[perm]),
                         (np.arange(pop)+rng.random())/pop),pop-1)]
            x,log,drift,e=x[merged],log[merged],drift[merged],e[merged]
            logw.fill(0.)
    windows=np.array_split(diag,10)
    block_means=np.array([np.mean(w) for w in windows if len(w)])
    assert len(block_means)>=8 and np.isfinite(block_means).all()
    return {'candidate':label,'n_particles':n,'dt':dt,'seed':seed,'walkers':pop,
            'initial':initial,'burn_time':step0*dt,'sample_time':len(diag)*8*dt,
            'energy_mixed':float(np.mean(diag)),'energy_growth':float(np.mean(growth)),
            'naive_block_stderr':float(block_means.std(ddof=1)/np.sqrt(len(block_means))),
            'block_energy_means':block_means.tolist(),'rms_radius_mixed':float(np.mean(radii)),
            'last_block_rms_radius':float(np.mean(radii[len(radii)*9//10:])),
            'acceptance':accepted/(pop*(step0+keep_steps)),'min_effective_walkers':essmin}


def _analytic_checks():
    # n=2, mu = 1/2, exactly representable Coulomb 1s guiding state.
    # In the center-of-mass frame the local energy is exactly -g^2/4.
    s = Trial((0,1),couplings('I_rank1_matched'),a=0.,b=0.)
    sc = np.geomspace(.01,30.,27)
    x = np.zeros((len(sc),2,3))
    x[:,0,0],x[:,1,0]=sc/2,-sc/2
    _,_,h=s(x)
    maxerr=float(np.max(abs(h+2.25)))
    assert maxerr < 1e-13
    return {'dimer_expected_exact':-2.25,'dimer_local_energy_max_abs_error':maxerr}


def _neutral_channel(out):
    rows=[]
    for label in sorted({r['candidate'] for r in out}):
        dt=min(r['dt'] for r in out if r['candidate']==label)
        energies={n:[r['energy_mixed'] for r in out
                     if r['candidate']==label and r['n_particles']==n and r['dt']==dt]
                  for n in (3,6)}
        rows.append({'candidate':label,'dt':dt,
            'trimer_energy_mean':float(np.mean(energies[3])),
            'hexamer_energy_mean':float(np.mean(energies[6])),
            'two_trimer_gap_estimate':float(2*np.mean(energies[3])-np.mean(energies[6])),
            'gap_minmax_seed_combination':[2*min(energies[3])-max(energies[6]),
                                         2*max(energies[3])-min(energies[6])],
            'interpretation':'Seed spread only, not an uncertainty bound or comparison to charged partitions.'})
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--quick',action='store_true')
    p.add_argument('--output',type=Path,default=Path('results/gauge_comparison/few_body/hexamer_dmc.json'))
    opts=p.parse_args()
    cfg=[]
    checks=_analytic_checks()
    for label in ('I_rank1_matched','II_rank2_eta_1'):
        for n in (3,6):
            times = (.02,.01) if opts.quick else (.025,.0125,.00625,.003125)
            for i,dt in enumerate(times):
                for j,seed in enumerate((770,1771)):
                    init='compact' if j==0 or n==3 else 'separated'
                    cfg.append((label,n,dt,seed+8*i,384 if opts.quick else (512 if j==0 else 768),
                                8. if opts.quick else 12.,16. if opts.quick else 24.,init))
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        out=[]
        for r in pool.map(_run,cfg):
            print(r['candidate'],r['n_particles'],r['dt'],r['seed'],
                  r['energy_mixed'],r['naive_block_stderr'],r['rms_radius_mixed'],flush=True)
            out.append(r)
    opts.output.parent.mkdir(exist_ok=True,parents=True)
    opts.output.write_text(json.dumps({
        'method':'Positive Jastrow trial, analytic Coulomb cusp, Metropolis-corrected drift diffusion, branched weights with systematic resampling, free internal kinetic energy.',
        'warning':'Mixed and growth estimates with finite dt/population/projection time. Block stderr is a within-ensemble diagnostic, not a systematic or rigorous uncertainty. The diffuse breakup may not equilibrate. No omission of attractive fragmentation thresholds is justified.',
        'controls':'Two initial conditions for N=6, compact and separated neutral trimers; seed, initial condition, and walker population are varied together, not independently. Multiple time steps. No fixed-node boundary imposed. Positive distinguishable-particle ground state also belongs to the identical-species bosonic sector.',
        'columns':'RMS radius is a mixed estimator, not a pure-state density observable.',
        'analytic_checks':checks, 'neutral_channel_finest_dt':_neutral_channel(out), 'results':out},indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
