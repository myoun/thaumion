"""Correlated free-space compact trials for spin-1/2 and bosonic sectors.

Fixed spin projections and the oscillator determinant's nodes are held
throughout. Positive Jastrow variational Monte Carlo is NOT fixed-node DMC.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .stage3_statistics import CASES
from .stage2_svm import couplings


class Trial:
    def __init__(self, occupations, fermionic, g, a, b):
        s=[]; spin=[]; groups=[]
        for species, occ in enumerate(occupations):
            offset=len(s)
            s.extend([species]*len(occ))
            spin.extend([j for _,j in occ])
            if fermionic[species]:
                for sig in (0,1):
                    ix=[(offset+i,orb-1) for i,(orb,ss) in enumerate(occ) if ss==sig]
                    if len(ix)>1:
                        assert ix[0][1]==-1
                        groups.append((np.array([i for i,_ in ix]),np.array([j for _,j in ix[1:]])))
        self.groups=groups
        self.L=sum(len(ix)-1 for ix,_ in groups)
        self.n=len(s)
        s,spin=np.array(s),np.array(spin)
        self.i,self.j=np.triu_indices(self.n,1)
        self.g=g[s[self.i],s[self.j]]
        like_spin=(s[self.i]==s[self.j])&(spin[self.i]==spin[self.j])&np.asarray(fermionic)[s[self.i]]
        self.cusp=self.g/(2+2*like_spin)
        self.a,self.b=a,b
        self.incidence=np.zeros((self.n,len(self.i)))
        self.incidence[self.i,np.arange(len(self.i))]=1
        self.incidence[self.j,np.arange(len(self.i))]=-1

    def evaluate(self,x, energy=False):
        rvec=x[:,self.i,:]-x[:,self.j,:]
        r=np.maximum(np.linalg.norm(rvec,axis=2),1e-100)
        z=1+self.b*r
        W=np.sum(x*x,axis=(1,2))
        log=-self.a*W/2+np.sum(self.cusp*r/z,axis=1)
        if energy:
            grad=np.zeros_like(x)
        for ix,cols in self.groups:
            if len(cols)==1:
                d=x[:,ix[1],cols[0]]-x[:,ix[0],cols[0]]
                with np.errstate(divide='ignore'):
                    log+=np.log(abs(d))
                if energy:
                    grad[:,ix[1],cols[0]]+=1/d
                    grad[:,ix[0],cols[0]]-=1/d
            else:
                mat=x[:,ix[1:,None],cols]-x[:,ix[0],cols][:,None,:]
                _,ld=np.linalg.slogdet(mat)
                log+=ld
                if energy:
                    dd=np.linalg.inv(mat).transpose(0,2,1)
                    grad[:,ix[1:,None],cols]+=dd
                    grad[:,ix[0],cols]-=dd.sum(axis=1)
        if not energy:
            return log
        gu=self.incidence@((self.cusp/z**2/r)[...,None]*rvec)
        base=self.a*(1.5*(self.n-1)+self.L)-.5*self.a**2*W
        # V - laplacian(U)/2; cancel the s-wave cusp analytically.
        pair=(self.g-2*self.cusp)/r+2*self.cusp*self.b*((2+self.b*r)/z**2+1/z**3)
        e=base+pair.sum(axis=1)-.5*np.sum(gu*gu,axis=(1,2))-np.sum(gu*(grad-self.a*x),axis=(1,2))
        return e, np.sqrt(W/self.n)


def _center(x):
    return x-x.mean(axis=1,keepdims=True)


def run(cfg):
    case,eta,n,sector,occ,ferm,a,b,seed,walkers,burn,production=cfg
    rng=np.random.default_rng(seed)
    trial=Trial(occ,ferm,couplings(case,eta),a,b)
    x=_center(rng.normal(scale=(2*a)**-.5,size=(walkers,trial.n,3)))
    log=trial.evaluate(x)
    step=.75/np.sqrt(trial.n*a)
    vals=[]; accepted=total=win=0
    for k in range(burn+production):
        y=x+step*_center(rng.normal(size=x.shape))
        ly=trial.evaluate(y)
        use=np.log(rng.random(walkers))<2*(ly-log)
        x[use]=y[use]
        log[use]=ly[use]
        if k<burn:
            win+=int(use.sum())
            if (k+1)%20==0:
                step*=np.exp(np.clip(win/(20*walkers)-.5,-.2,.2))
                win=0
        else:
            accepted+=int(use.sum())
            total+=walkers
            if (k-burn)%5==0:
                e,r=trial.evaluate(x,True)
                vals.append([float(e.mean()),float(np.mean(r*r)),float(np.mean(e*e))])
    ar=np.array(vals)
    assert np.isfinite(ar).all()
    blocks=np.array([part.mean(axis=0) for part in np.array_split(ar,12)])
    mean=ar.mean(axis=0)
    return dict(candidate=case,eta=eta,n_particles=n,sector=sector,seed=seed,walkers=walkers,
                occupations=occ,fermionic_species=ferm,gaussian_a=a,jastrow_b=b,burn=burn,
                production=production,sample_stride=5,energy=mean[0],
                block_stderr=blocks[:,0].std(ddof=1)/np.sqrt(len(blocks)),
                rms_radius=np.sqrt(mean[1]), local_energy_std=np.sqrt(max(0.,mean[2]-mean[0]**2)),
                acceptance=accepted/total, final_step=step, blocks=blocks.tolist())


def parallel(cfg, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out=[]
        for r in pool.map(run,cfg):
            out.append(r)
            print(r['candidate'],r['n_particles'],r['sector'],r['seed'],
                  round(r['energy'],4), round(r['block_stderr'],4),flush=True)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--quick',action='store_true')
    p.add_argument('--audit',action='store_true')
    p.add_argument('--audit-output',type=Path,default=Path('results/gauge_comparison/many_body/statistics_vmc_audit.json'))
    p.add_argument('--reference',type=Path,default=Path('results/gauge_comparison/many_body/statistics_comparison.json'))
    p.add_argument('--output',type=Path,default=Path('results/gauge_comparison/many_body/statistics_vmc.json'))
    a=p.parse_args()
    if a.audit:
        rows=json.loads(a.output.read_text())['production']
        cfg=[]
        for r in rows:
            if (r['seed']==7514 and r['n_particles']==12 and
                r['candidate'] in ('I_rank1_matched','II_rank2_eta_0p5') and
                r['sector'] in ('boson_or_distinguishable','spin_1_2_min_polarization')):
                base=tuple(r[k] for k in ('candidate','eta','n_particles','sector',
                    'occupations','fermionic_species','gaussian_a','jastrow_b'))
                cfg.extend((*base,seed,256,800,5200) for seed in (753001,913260))
        assert len(cfg)==8
        audited=parallel(cfg,a.workers)
        a.audit_output.write_text(json.dumps(dict(method='Same pilot-selected ansatz as production; independently seeded longer and wider Monte Carlo.',
            comparison='This tests sampling, not optimization or nodal bias.', results=audited), indent=2,allow_nan=False)+'\n')
        return
    rows=json.loads(a.reference.read_text())['rows']
    groups={}
    chosen={x[0] for x in CASES if x[1] in (0.,.5,1.)}
    for row in rows:
        c,n,tag=(row[k] for k in ('candidate','n_particles','sector'))
        if (c not in chosen and n!=12) or n not in (6,9,12):
            continue
        if a.quick and (n!=12 or c not in chosen or tag=='A_bosonic_BC_spin_1_2_min_polarization'):
            continue
        key=c,row['eta'],n,tag
        groups[key]=(row['occupied_s0_px1_py2_pz3'],row['species_fermionic'],row['width_inverse']**2)
    args=[]
    for key,(occ,ferm,a0) in groups.items():
        for f in (.45,.9,1.55):
            for b in (.4,.85) if not a.quick else (.65,):
                args.append((*key,occ,ferm,a0*f,b,1829,48,90,220))
    pilot=parallel(args,a.workers)
    args=[]
    for key,(occ,ferm,_) in groups.items():
        c,eta,n,tag=key
        best=min((x for x in pilot if (x['candidate'],x['n_particles'],x['sector'])==(c,n,tag)),
                 key=lambda x:x['energy'])
        for seed in (7514,32111,55187) if not a.quick else (7514,32111):
            args.append((*key,occ,ferm,best['gaussian_a'],best['jastrow_b'],seed,
                         128 if not a.quick else 64,400 if not a.quick else 120,2400 if not a.quick else 500))
    production=parallel(args,a.workers)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps({'method':__doc__.strip(),
        'limitations':'Pilot minimum used only to select ansatz; production has independent RNG. Reported statistical means estimate a variational expectation, not a certified numerical upper bound. Limited common width and Jastrow cutoff; single determinant per species, fixed spin projections, no optimizer over nodes. Near-node fluctuations, time correlations, and compact ansatz biases remain. No upper-bound differences as physical gaps.',
        'energy_blocks_columns':['E','mean_R_squared','E_squared'],
        'pilot':pilot,'production':production},separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
