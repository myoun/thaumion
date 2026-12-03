"""Spin-projected free-space Coulomb VMC using compact and projected trimer trials."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from .stage2_svm import couplings

LABELS=(('I_rank1_matched',1.),('II_rank2_eta_0.5',.5),('II_rank2_eta_1',1.))
SECTORS={'fermion_ABC':(True,True,True),'boson_A_fermion_BC':(False,True,True),
         'boson_ABC':(False,False,False)}
FAMILIES=('compact','partial','separated')
SRC=r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#define NMAX 12
#define MMAX 4
#define GGMAX 6
void eval4(int nw,int n,int m,int nt,int ng,int norient,int ener,
           const double *x,const uint8_t *asg,const double *signs,
           const uint8_t *fl,const uint8_t *fr,
           const double *D,const double *g,const double *cusp,double a,double beta,
           double d,double *out,double *pot,double *canc) {
 double gamma=a/6.-d/18., c2=d/3.;
 double clamp=1e-240;
 for(int w=0;w<nw;w++){
   const double *z=x+(size_t)w*n*3;
   double jlog=0., ee=0., vp=0., dX=0.;
   double G[3*NMAX]={0.};
   for(int i=0;i<3*n;i++) dX+=z[i]*z[i];
   for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){
     const double dx=z[3*i]-z[3*j],dy=z[3*i+1]-z[3*j+1],dz=z[3*i+2]-z[3*j+2];
     const double r=fmax(sqrt(dx*dx+dy*dy+dz*dz),1e-30), b=1./(1.+beta*r);
     const double v=g[i*n+j], c=cusp[i*n+j];
     jlog+=c*r*b;
     if(ener){
       double f=c*b*b/r;
       G[3*i]+=f*dx; G[3*j]-=f*dx;
       G[3*i+1]+=f*dy; G[3*j+1]-=f*dy;
       G[3*i+2]+=f*dz; G[3*j+2]-=f*dz;
       vp+=v/r;
       ee+=(v-2.*c)/r+2.*c*beta*((1.+b)*b+b*b*b);
     }
   }
   double mix=0., norm=0., mixE=0., maxv=0.;
   if(nt==0){
     /* Closed-form compact oscillator determinants: disjoint unlike groups,
        linear same-spin pair differences; signed sums over Cartesian orientations. */
     double Dg[3*NMAX]={0.};
     for(int k=0;k<norient;k++){
       double ps[GGMAX];
       double prod=1.;
       for(int i=0;i<ng;i++){
         ps[i]=z[3*fr[i]+k]-z[3*fl[i]+k]; prod*=ps[i];
       }
       mix+=prod; norm+=fabs(prod);
       if(ener) for(int i=0;i<ng;i++){
         double ex=1.;
         for(int j=0;j<ng;j++) if(i!=j) ex*=ps[j];
         Dg[3*fr[i]+k]+=ex;
         Dg[3*fl[i]+k]-=ex;
       }
     }
     if(ener){
       double gd=0., gz=0.;
       for(int i=0;i<3*n;i++){ gd+=G[i]*Dg[i]; gz+=G[i]*z[i]; }
       mixE=(a*(1.5*(n-1)+ng)-.5*a*a*dX+a*gz)*mix-gd;
     }
   } else {
     maxv=-INFINITY;
     for(int t=0;t<nt;t++){
       const uint8_t *cl=asg+(size_t)t*n;
       double S[3*MMAX]={0.};
       for(int i=0;i<n;i++) for(int h=0;h<3;h++) S[3*cl[i]+h]+=z[3*i+h];
       double v=0.;
       for(int h=0;h<3*m;h++) v+=gamma*S[h]*S[h]+c2*S[h]*D[h];
       if(v>maxv){
         double fac=exp(maxv-v); mix*=fac; norm*=fac; mixE*=fac; maxv=v;
       }
       const double wgt=exp(v-maxv)*signs[t];
       mix+=wgt; norm+=fabs(wgt);
       if(ener){
         double ex=1.5*a*(n-1)-3.*gamma*(n-3);
         for(int i=0;i<n;i++) for(int h=0;h<3;h++){
           const double f=-a*z[3*i+h]+2.*gamma*S[3*cl[i]+h]+c2*D[3*cl[i]+h];
           ex-=.5*f*f+f*G[3*i+h];
         }
         mixE+=wgt*ex;
       }
     }
   }
   if(ener) {
     for(int i=0;i<3*n;i++) ee-=.5*G[i]*G[i];
     out[w]=ee+(fabs(mix)>clamp?mixE/mix:0.);
     pot[w]=vp;
   } else out[w]=log(fmax(clamp,fabs(mix)))+maxv-.5*a*dX+jlog;
   canc[w]=fabs(mix)/fmax(clamp,norm);
 }
}
"""


@lru_cache(maxsize=1)
def ckernel():
    key=hashlib.sha256(SRC.encode()).hexdigest()[:14]
    dest=Path(tempfile.gettempdir())/f'thaumion-stage4-vmc-{key}.so'
    if not dest.exists():
        with tempfile.TemporaryDirectory(prefix='stage4-vmc-') as dirname:
            f=Path(dirname)/'kernel.c'; out=f.with_suffix('.so')
            f.write_text(SRC)
            subprocess.run(['cc','-O3','-fPIC','-shared',str(f),'-o',str(out),'-lm'],capture_output=True,check=True)
            out.replace(dest)
    lib=ctypes.CDLL(str(dest))
    f=lib.eval4
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    uint=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
    f.argtypes=(ctypes.c_int,)*7+(ptr,uint,ptr,uint,uint,ptr,ptr,ptr,ctypes.c_double,
                            ctypes.c_double,ctypes.c_double,ptr,ptr,ptr)
    f.restype=None
    return f


def center(x):
    return x-x.mean(axis=-2,keepdims=True)


def _parity(order):
    return -1. if sum(i>j for k,i in enumerate(order) for j in order[k+1:])%2 else 1.


@lru_cache(maxsize=32)
def projected_terms(n,ferm):
    tag=np.arange(n)%3
    cluster=np.arange(n)//3
    spin=cluster%2
    groups=[]
    for j,is_fermion in enumerate(ferm):
        if is_fermion:
            groups.extend((np.flatnonzero((tag==j)&(spin==s)),True) for s in (0,1))
        else:
            groups.append((np.flatnonzero(tag==j),False))
    ps=[[(np.array(p,dtype=int),_parity(p) if f else 1.) for p in itertools.permutations(i)] for i,f in groups]
    terms=[]; signs=[]
    for selection in itertools.product(*ps):
        labels=cluster.copy()
        pref=1.
        for (indices,_),(order,sign) in zip(groups,selection):
            labels[indices]=cluster[order]
            pref*=sign
        terms.append(labels); signs.append(pref)
    return np.array(terms,dtype=np.uint8),np.array(signs),[(i[0],i[1]) for i,f in groups if f and len(i)>1]


def geometry(m,family,length):
    if m==1 or family=='compact':
        return np.zeros((m,3))
    if family=='partial':
        # Two adjacent trimers form a tight subcluster, others remain farther apart.
        if m==2:
            return np.array([[-length/2,0.,0.],[length/2,0.,0.]])
        if m==3:
            return center(np.array([[-.50,0.,0.],[.50,0.,0.],[0.,length,0.]]))
        return np.array([[-.50,-length/2,0.],[.50,-length/2,0.],[-.50,length/2,0.],[.50,length/2,0.]])
    angles=2*np.pi*np.arange(m)/m
    radial=length/(2*np.sin(np.pi/m))
    return center(radial*np.column_stack((np.cos(angles),np.sin(angles),np.zeros(m))))


class Trial:
    def __init__(self,n,v_species,ferm,family,a,b,d,length,norient=1):
        self.n=n; self.m=n//3; self.a=a; self.b=b; self.d=d; self.family=family
        self.norient=norient
        self.D=np.ascontiguousarray(geometry(self.m,family,length))
        types=np.arange(n)%3
        spin=(np.arange(n)//3)%2
        self.g=np.ascontiguousarray(v_species[types[:,None],types[None,:]])
        same=(types[:,None]==types[None,:])&(spin[:,None]==spin[None,:])&np.array(ferm)[types][:,None]
        self.cusp=np.ascontiguousarray(self.g/(2.+2.*same))
        asg,sg,like=projected_terms(n,tuple(ferm))
        self.asg=asg if family!='compact' else np.zeros((0,n),dtype=np.uint8)
        self.signs=sg if family!='compact' else np.zeros(0)
        self.fl=np.array([j[0] for j in like],dtype=np.uint8)
        self.fr=np.array([j[1] for j in like],dtype=np.uint8)
        if norient>1 and family!='compact':
            raise ValueError('orientation mixture currently implemented only for compact determinant')
    def __call__(self,x,energy=False):
        x=np.ascontiguousarray(x,dtype=float)
        out=np.empty(len(x)); pot=np.empty(len(x)); canc=np.empty(len(x))
        ckernel()(len(x),self.n,self.m,len(self.asg),len(self.fl),self.norient,int(energy),
                  x,self.asg,self.signs,self.fl,self.fr,self.D,self.g,self.cusp,self.a,self.b,
                  self.d,out,pot,canc)
        return (out,pot,canc) if energy else out


def run(cfg):
    cfg=dict(cfg)
    label,n,sector,family=(cfg[k] for k in ('candidate','n','sector','family'))
    rng=np.random.default_rng(cfg['seed'])
    trial=Trial(n,couplings(label,cfg['eta']),SECTORS[sector],family,cfg['a'],cfg['b'],
                cfg['d'],cfg['length'],cfg.get('norient',1))
    pop=cfg['walkers']
    scale=np.sqrt(.5/cfg['a'])
    x=scale*rng.normal(size=(pop,n,3))
    if family!='compact':
        x+=np.repeat(trial.D,3,axis=0)[None]
        x+=np.repeat(rng.normal(size=(pop,n//3,3))*np.sqrt(.5/cfg['d']),3,axis=1)
    x=center(x); log=trial(x)
    step=.65*scale
    step_group=.3/max(.25,np.sqrt(cfg['d']))
    accepted=0; total=0; accum=0; stats=[]
    for it in range(cfg['burn']+cfg['steps']):
        if family!='compact' and it%4==0:
            delta=np.repeat(rng.normal(size=(pop,n//3,3))*step_group,3,axis=1)
        else:
            delta=rng.normal(size=x.shape)*step
        y=x+center(delta); yl=trial(y)
        take=np.log(rng.random(pop))<2*(yl-log)
        x[take],log[take]=y[take],yl[take]
        if it<cfg['burn']:
            accum+=int(take.sum())
            if (it+1)%30==0:
                factor=np.exp(np.clip(accum/(30*pop)-.52,-.23,.23))
                step*=factor; step_group*=factor; accum=0
        else:
            accepted+=int(take.sum()); total+=pop
            if (it-cfg['burn'])%5==0:
                e,p,c=trial(x,True)
                rs=np.mean(np.sum(x*x,axis=-1),axis=-1)
                stats.append([e.mean(),p.mean(),rs.mean(),np.mean(e*e),
                              np.mean(c<1e-6),np.quantile(c,.02)])
    z=np.asarray(stats)
    if not np.isfinite(z).all(): raise RuntimeError(f'nonfinite VMC {cfg}')
    blocks=np.array([a.mean(axis=0) for a in np.array_split(z,min(len(z),12))])
    avg=z.mean(axis=0)
    return dict(cfg,energy=float(avg[0]),potential=float(avg[1]),kinetic=float(avg[0]-avg[1]),
                rms_radius=float(np.sqrt(avg[2])),
                local_energy_std=float(np.sqrt(max(0.,avg[3]-avg[0]**2))),
                empirical_block_stderr=float(blocks[:,0].std(ddof=1)/np.sqrt(len(blocks))),
                node_cancellation_fraction=float(avg[4]),
                mean_block_second_percentile_sign_magnitude=float(avg[5]),
                acceptance=accepted/total,final_step=float(step),
                variational_estimate=True,permutation_terms=len(trial.asg),blocks=blocks.tolist())


def _write(path,out):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def proposed_coordinates(config,quick=False):
    """Equal pilot budget for a given candidate/N/sector and competing families."""
    c,eta,n,sector,family=config
    widths={1.:(1.,1.65),.5:(1.35,2.20)}
    x,y=widths[eta]
    if c.startswith('I'):
        x,y=.55,1.0
    if n==3:
        x,y=.55*x,.68*y
    grid=list(itertools.product((x,y),(.35,.75),(.16,.46)))
    if quick: grid=grid[::2]
    out=[]
    for i,(a,b,dscale) in enumerate(grid):
        length=(1.5,2.5) if n==6 else (2.7,4.2)
        if family=='separated': length=(5.,8.)
        if family=='compact':
            length=(0.,0.)
            # When cluster d is irrelevant, spend that pilot dimension on a
            # different oscillator width instead of repeating the same trial.
            a*=.82 if dscale<.3 else 1.12
        out.append(dict(candidate=c,eta=eta,n=n,sector=sector,family=family,
                        a=a,b=b,d=a*dscale,length=length[int(dscale>.3)],
                        seed=8421,walkers=(24 if quick else 32),
                        burn=(45 if quick else 75),steps=(90 if quick else 150),phase='pilot'))
    return out


def _job_sets(quick=False):
    for c,eta in LABELS:
        for n in (6,9,12):
            for sec in SECTORS:
                for fam in FAMILIES:
                    if sec=='boson_ABC' and n==12 and fam!='compact': continue
                    yield c,eta,n,sec,fam
            if n==6:
                yield c,eta,3,'fermion_ABC','compact'


def _identifier(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:18]


def _cached_run(cfg,cache):
    p=cache/f'{_identifier(cfg)}.json'
    if p.exists(): return json.loads(p.read_text())
    r=run(cfg); _write(p,r)
    return r


def _cg_trimer_references():
    root=Path(__file__).resolve().parents[2]
    src=root/'results/gauge_comparison/few_body/neutral_trimer.json'
    if not src.is_file():
        return {}
    rows=json.loads(src.read_text())['cases']
    results={}
    for label,_ in LABELS:
        same=[x for x in rows if x['candidate']==label and x['masses']==[1.,1.,1.]]
        if same:
            results[label]=min(x['basis_ladder'][-1]['energy_upper'] for x in same)
    return results


def _collect(groups, rows, out, profile):
    prod=[z for z in rows if z['phase'] in ('production','diffuse_audit','multinode_audit')]
    summary=[]
    for c,eta,n,sector,fam in groups:
        values=[z for z in prod if (z['candidate'],z['n'],z['sector'],z['family'],z['phase'])==(c,n,sector,fam,'production')]
        if not values: continue
        e=np.array([z['energy'] for z in values])
        er=np.array([z['empirical_block_stderr'] for z in values])
        envelope=max(float(np.ptp(e)),float(er.max()))
        summary.append(dict(candidate=c,eta=eta,n=n,sector=sector,family=fam,
                       energy=float(e.mean()),energy_per_particle=float(e.mean()/n),
                       empirical_envelope=envelope,
                       rms_radius=float(np.sqrt(np.mean([z['rms_radius']**2 for z in values]))),
                       seeds=[z['seed'] for z in values],each_energy=e.tolist(),each_stderr=er.tolist(),
                       a=values[0]['a'],b=values[0]['b'],d=values[0]['d'],length=values[0]['length']))
    lookup={(a['candidate'],a['n'],a['sector'],a['family']):a for a in summary}
    for row in summary:
        c,n,sec,fam=(row[k] for k in ('candidate','n','sector','family'))
        small=(lookup.get((c,n-3,sec,fam)) or lookup.get((c,n-3,'fermion_ABC',fam))
               if n-3>=6 else lookup.get((c,3,'fermion_ABC','compact')))
        tr=lookup.get((c,3,'fermion_ABC','compact'))
        if small and tr:
            row['same_family_add_trimer_upper_estimate']=small['energy']+tr['energy']-row['energy']
            row['same_family_add_trimer_observed_envelope']=sum(a['empirical_envelope'] for a in (small,tr,row))
    phases=[]
    cg=_cg_trimer_references()
    for c,eta,n,s in sorted(set((a['candidate'],a['eta'],a['n'],a['sector']) for a in summary)):
        if n==3: continue
        v=sorted([a for a in summary if (a['candidate'],a['n'],a['sector'])==(c,n,s)],key=lambda a:a['energy'])
        ec=next((z for z in v if z['family']=='compact'),None)
        ep=next((z for z in v if z['family']=='partial'),None)
        es=next((z for z in v if z['family']=='separated'),None)
        tr=lookup.get((c,3,'fermion_ABC','compact'))
        row=dict(candidate=c,n=n,sector=s,trial_family_ranking=[a['family'] for a in v],
                 compact=ec,partially_clustered=ep,separated_finite_guide=es,
                 neutral_dissociation_independent_trimer_upper=float(n/3*tr['energy']) if tr else None,
                 neutral_dissociation_stage1_CG_upper=n/3*cg[c] if c in cg else None,
                 best_sampled_minus_stage1_CG_neutral_channel=v[0]['energy']-n/3*cg[c] if c in cg else None,
                 warning='Only competition among trial expectations; neither finite localization nor differences between upper estimates are spectral gap bounds.')
        aud=[z for z in prod if z['candidate']==c and z['n']==n and z['sector']==s and z['phase']!='production']
        av={p:float(np.mean([z['energy'] for z in aud if z['phase']==p])) for p in sorted({z['phase'] for z in aud})}
        if av:
            options={p['family']:p['energy'] for p in v}|av
            key=min(options,key=options.get)
            row.update(audit_family_energies=av,best_including_audit_family=key,
                       best_including_audit_energy=options[key],
                       best_including_audit_minus_stage1_CG_neutral_channel=options[key]-n/3*cg[c] if c in cg else None)
        if ec and es:
            row.update(finite_separated_minus_compact=es['energy']-ec['energy'],
                       finite_separated_minus_compact_observed_envelope=es['empirical_envelope']+ec['empirical_envelope'])
        phases.append(row)
    best={(r['candidate'],r['n'],r['sector']):min(
          (r[k] for k in ('compact','partially_clustered','separated_finite_guide') if r[k]),
          key=lambda p:p['energy']) for r in phases}
    for r in phases:
        c,n,sec=(r[k] for k in ('candidate','n','sector'))
        win=best[(c,n,sec)]
        tri=lookup.get((c,3,'fermion_ABC','compact'))
        lower=best.get((c,n-3,sec)) if n>6 else tri
        if tri is not None and lower is not None:
            r['best_family_add_trimer_VMC_upper_difference']=lower['energy']+tri['energy']-win['energy']
            r['best_family_add_trimer_observed_control_envelope']=sum(
                z['empirical_envelope'] for z in (lower,tri,win))
            if c in cg:
                r['best_family_add_trimer_stage1_CG_ABC_mixed_upper_difference']=(
                    (lower['energy'] if n>6 else cg[c])+cg[c]-win['energy'])
    method=dict(
        hamiltonian='Free-space translationally invariant equal-mass Coulomb Hamiltonian. Strongest unlike coefficient -3; m0 alpha0^2 energy units.',
        compact='Composition- and spin-resolved harmonic Slater determinant(s), COM-free, times the common cusp-safe Jastrow.',
        partial='Signed spin-resolved sum of correlated trimer Gaussian products, two adjacent centers near while others farther apart; inter-center widths independent of internal trimer widths.',
        separated='Same signed projection and inter/internal widths as partial; all centers scaled farther apart. Structural pins are in wavefunctions, not external Hamiltonian. Center-localization kinetic cost remains at finite width and separation.',
        n6_note='The N=6 compact trial has no like-spin nodes and is identical across sectors. Cluster trials need not be identical: Bose symmetry includes permuting opposite spins assigned to different trimers in a fixed spin representation. Separate calculations retained.',
        n12_all_boson='Only compact control included for N=12. Exact 4! cubed site permutations were not sampled in the clustered all-boson ansatz.',
        spin_scope='Minimal spin polarization independently in each fermionic species; states are not claimed total-spin eigenstates. No fixed-node DMC, no backflow.',
        error='Mean of independent production seeds; empirical envelope max of seed spread and largest within-chain block stderr. Finite pilot-grid, nodal, localization and equilibration bias not represented.',
        neutral_reference='Same level ABC VMC and stronger audited Stage-I explicitly trial-upper ABC are shown separately. Above a channel upper cannot refute physical binding; below a channel upper alone cannot certify it.',
        profile=profile)
    _write(out/'fermionic_aggregation.json',dict(method=method, rankings=summary, raw_file='stage4_aggregation_raw.json',
           audit=[a for a in prod if a['phase']!='production']))
    _write(out/'cluster_competition.json',dict(method=method, rows=phases))
    _write(out/'stage4_aggregation_raw.json',dict(method=method, runs=rows))


def figures(out,plot):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a=json.loads((out/'fermionic_aggregation.json').read_text())['rankings']
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
    colors={'compact':'C0','partial':'C1','separated':'C2'}
    for j,(c,_) in enumerate(LABELS):
        for i,sec in enumerate(('fermion_ABC','boson_A_fermion_BC')):
            ax=axes[i,j]
            for fam in FAMILIES:
                vals=[z for z in a if z['candidate']==c and z['family']==fam and z['n']>=6 and
                      z['sector']==sec]
                vals.sort(key=lambda z:z['n'])
                if vals:
                    ax.errorbar([z['n'] for z in vals],[z['energy_per_particle'] for z in vals],
                                yerr=[z['empirical_envelope']/z['n'] for z in vals],
                                marker='o',label=fam,color=colors[fam],capsize=3)
            ax.set(title=c.replace('_',' ')+' / '+sec.replace('_',' '),xlabel='N',ylabel='VMC energy / N')
            ax.grid(alpha=.3)
    axes[0,0].legend(fontsize=8)
    fig.tight_layout(); plot.mkdir(parents=True,exist_ok=True)
    fig.savefig(plot/'stage4_fermionic_aggregation.png',dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--profile',choices=('quick','standard','smoke'),default='standard')
    p.add_argument('--output',type=Path,default=Path('results/gauge_comparison/many_body'))
    p.add_argument('--figures',type=Path,default=Path('results/gauge_comparison/figures'))
    p.add_argument('--cache',type=Path,default=Path(tempfile.gettempdir())/'thaumion-stage4-aggregation-cache')
    a=p.parse_args()
    quick=a.profile!='standard'
    groups=list(_job_sets(quick))
    if a.profile=='smoke':
        groups=[('I_rank1_matched',1.,6,'fermion_ABC',z) for z in FAMILIES]
    a.cache.mkdir(parents=True,exist_ok=True)
    configs=[p for g in groups for p in proposed_coordinates(g,quick)]
    rows=[]
    for phase in ('pilot','production','audit'):
        if phase=='production':
            args=[]
            for c,eta,n,s,f in groups:
                sub=[z for z in rows if (z['candidate'],z['n'],z['sector'],z['family'])==(c,n,s,f)]
                win=min(sub,key=lambda x:x['energy'])
                base={k:win[k] for k in ('candidate','eta','n','sector','family','a','b','d','length')}
                args.extend(dict(base,phase='production',seed=sd,walkers=(48 if quick else 90),
                                 burn=(120 if quick else 240),steps=(550 if quick else 1000)) for sd in (15103,49211))
            configs=args
        if phase=='audit':
            if a.profile=='smoke': break
            configs=[]
            for c,eta in LABELS:
                for sec in ('fermion_ABC','boson_A_fermion_BC'):
                    b=[z for z in rows if z['phase']=='production' and z['candidate']==c and z['n']==12
                       and z['sector']==sec and z['seed']==15103]
                    for z in b:
                        if z['family'] not in ('compact','separated'): continue
                        v={k:z[k] for k in ('candidate','eta','n','sector','family','a','b','d','length')}
                        if z['family']=='compact':
                            v.update(phase='multinode_audit',norient=3)
                        else:
                            v.update(phase='diffuse_audit',d=z['a']*.04,length=15.)
                        configs.extend(dict(v,seed=sd,walkers=(48 if quick else 90),burn=(120 if quick else 240),
                                            steps=(550 if quick else 1000)) for sd in (15103,49211))
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            fs=[pool.submit(_cached_run,x,a.cache) for x in configs]
            for i,f in enumerate(as_completed(fs),1):
                r=f.result(); rows.append(r)
                print(phase,i,len(configs),r['candidate'],r['n'],r['sector'],r['family'],
                      r['seed'],r['energy'],r['empirical_block_stderr'],r['rms_radius'],flush=True)
                if i%18==0 and phase!='pilot':
                    _collect(groups,rows,a.output,a.profile)
    _collect(groups,rows,a.output,a.profile)
    if a.profile!='smoke': figures(a.output,a.figures)


if __name__=='__main__':
    main()
