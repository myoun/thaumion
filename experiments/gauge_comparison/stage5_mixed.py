"""Dynamical ordinary/mana Coulomb clusters under a calibrated kinetic portal."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .stage2_fragments import exact_model, dimer
from .stage2_svm import (CoulombCG, _draw, _optimize_single, _partitions,
                         _solve, _summarize)
from .stage4_mass_thresholds import optimize

NAMES='peABC'
ALL=tuple(range(5))
TOY='toy_mu_matched'
REAL='proton_electron_ratio_mu_matched'
LIGHT='toy_mana_mass_point1'
HEAVY='toy_mana_mass_10'
CANDIDATES=(('I_rank1_matched',None),('II_rank2_eta_0.5',.5),('II_rank2_eta_1',1.))
OUT=Path('results/gauge_comparison/portals')
FIG=Path('results/gauge_comparison/figures/stage5/mixed_thresholds.png')
P_E_RATIO=F('1836.15267343')


def name(indices): return ''.join(NAMES[i] for i in indices)


def calibrated_portal(eta, c, ratio=F(1), axis=0):
    """Fixed e-p |g|=1 and rational coefficients, including mana Gram correction."""
    c,ratio=F(c),F(ratio)
    if ratio<=0:
        raise ValueError('Coupling ratio must be positive')
    q,base,s=exact_model(eta)
    rank=len(q[0])
    if not 0<=axis<rank:
        raise ValueError('Unavailable gauge axis')
    aw=tuple((F(1),F(str(eta)) if eta is not None else F(0))[:rank])
    s*=ratio
    q=np.array(q,dtype=int)
    t=float(c)/np.sqrt(float(s*aw[axis]))
    eps=np.zeros(rank); eps[axis]=t/np.sqrt(1+t*t)
    s0=1-float(eps@eps)
    K=np.eye(rank+1); K[0,1:]=K[1:,0]=eps
    currents=np.zeros((5,rank+1))
    currents[:2,0]=np.sqrt(s0)*np.array([1.,-1.])
    currents[2:,1:]=q*np.sqrt(float(s)*np.asarray(aw,dtype=float))
    kin_inv=np.linalg.inv(K)
    gram=currents@kin_inv@currents.T
    exact=[]
    for i in ALL:
        row=[]
        for j in ALL:
            if i<2 and j<2:
                g=F((-1)**(i+j))
            elif i<2 or j<2:
                a,b=(i,j) if i<2 else (j,i)
                g=-((-1)**a)*c*int(q[b-2,axis])
            else:
                g=ratio*base[i-2][j-2]+c*c*int(q[i-2,axis])*int(q[j-2,axis])
            row.append(g)
        exact.append(tuple(row))
    exact=tuple(exact)
    assert np.allclose(gram,np.asarray(exact,dtype=float),rtol=1e-11,atol=1e-12)
    S=np.eye(rank+1)
    S[0,1]=.27
    if rank==2: S[2,0]=-.34
    Knew=S.T@K@S
    Gnew=(currents@S)@np.linalg.inv(Knew)@(currents@S).T
    mineig=float(np.min(np.linalg.eigvalsh(K)))
    assert mineig>0 and np.allclose(Gnew,gram,atol=2e-11,rtol=1e-11)
    assert exact[0][1]==F(-1) and sum(exact[0][j] for j in (2,3,4))==0
    return exact,{'K':K.tolist(),'K_min_eigenvalue':mineig,'epsilon_vector':eps.tolist(),
        'bare_current_matrix_dimensionless':currents.tolist(),
        'basis_invariance_max_abs_error':float(np.max(abs(Gnew-gram))),
        'pair_coefficients_exact':[list(map(str,r)) for r in exact],
        'alpha_ordinary_matched_exact':str(-exact[0][1]),'portal_c_exact':str(c),
        'alpha_ratio_exact':str(ratio),'axis':axis,
        'ordinary_bare_mana_charges_zero':True}


def masses(setup):
    if setup==TOY: return (F(2),F(2),F(1),F(1),F(1))
    if setup in (LIGHT,HEAVY):
        z=F(1,10) if setup==LIGHT else F(10)
        return (F(2),F(2),z,z,z)
    if setup==REAL:
        return (1+P_E_RATIO,1+1/P_E_RATIO,F(1),F(1),F(1))
    raise ValueError(setup)


@lru_cache(None)
def breaks(indices):
    """Unordered index-set partitions; each species exists once in C."""
    if not indices: return ((),)
    head,*tail=indices
    rows=[]
    for p in breaks(tuple(tail)):
        rows.append(((head,),*p))
        for k,part in enumerate(p):
            rows.append(tuple(sorted((*p[:k],*p[k+1:],(head,*part)))))
    out=tuple(sorted(set(rows),key=lambda p:(len(p),p)))
    return out


def components(group,v):
    clusters=[]
    for i in group:
        neighbors=[c for c in clusters if any(v[i][j]<0 for j in c)]
        clusters=[c for c in clusters if c not in neighbors]
        clusters.append(tuple(sorted((i,*(k for sub in neighbors for k in sub)))))
    return tuple(sorted(clusters))


class MixedCG(CoulombCG):
    """Distinguishable, translationally invariant CG, with five species labels."""
    def __init__(self,group,mm,v):
        self.species=group
        self.m=np.asarray([mm[i] for i in group],dtype=float)
        self.V_species=np.asarray(v,dtype=float)
        self.g=np.diag(.5/self.m[:-1])+.5/self.m[-1]
        n=self.n=len(group)
        self.pairs=list(combinations(range(n),2))
        self.pair_species=[NAMES[group[i]]+NAMES[group[j]] for i,j in self.pairs]
        self.pair_labels=list(self.pair_species)
        self.pair_orbits=[]
        coords=np.vstack((np.eye(n-1),np.zeros((1,n-1))))
        self.terms=np.array([coords[i]-coords[j] for i,j in self.pairs])
        self.outer=self.terms[:,:,None]*self.terms[:,None,:]
        self.v=np.array([self.V_species[group[i],group[j]] for i,j in self.pairs])
        self.perm=np.eye(n-1)[None]
        self.det_const=(n-1)*np.log(2.)


def templates(model):
    # Widths only set basis proposals. The true pair interactions remain unchanged.
    mass=model.m
    mu=np.array([mass[i]*mass[j]/(mass[i]+mass[j]) for i,j in model.pairs])
    attractive=np.maximum(0.,-model.v)
    cs=.75*(mu*attractive)**2
    a0=max(1e-3,max(cs))
    cut=[('compact',.28*a0/model.n+cs/model.n)]
    for sizes in ((3,2),(4,1),(3,1,1),(2,2,1),(2,1,1,1),(3,1),(2,2),(2,1,1),(2,1)):
        if sum(sizes)!=model.n: continue
        score=[]
        for p in _partitions(sizes,model.n):
            mask=np.array([any(i in sub and j in sub for sub in p) for i,j in model.pairs])
            nm='+'.join(name(tuple(model.species[i] for i in sub)) for sub in p)
            strength=np.sum(cs[mask])
            score.append((strength,nm,np.where(mask,cs+.18*a0,.00015*a0)))
        for _,nm,ex in sorted(score,key=lambda x:-x[0])[:4]:
            cut.append((nm,ex))
        for _,nm,ex in score:
            if set(nm.split('+')) in ({'pe','ABC'},{'p','ABC'},{'e','ABC'}):
                cut.append((nm,ex))
    for k in np.argsort(model.v)[:3]:
        if model.v[k]<0:
            e=np.full(len(cs),.0002*a0)
            e[k]=cs[k]
            cut.append(('dimer',e))
    return cut


def ritz(group,mm,v,sizes,seed,retain=False):
    model=MixedCG(group,mm,v)
    rng=np.random.default_rng(seed)
    cut=templates(model)
    chosen=[x for x in cut[:4] if x[0]!='dimer']
    opts=[(*_optimize_single(model,w,maxiter=45),tag) for tag,w in chosen]
    opts.sort(key=lambda tx:tx[1])
    b=np.array([opts[0][0]])
    S,H,_,_=model.kernels(b,b)
    ladder=[]
    for idx in range(1,sizes[-1]):
        E,c,X,ex,*_=_solve(S,H)
        sampling=np.maximum(c*c/np.sum(c*c),.12/len(c));sampling/=sampling.sum()
        C,_=_draw(rng,model,cut,b,sampling,22,4.5 if len(group)>3 else 3.0)
        if idx==1:
            C=np.concatenate((C,[x[0] for x in opts[1:]],model.from_bonds(np.array([w for _,w in cut]))))
        eig=np.linalg.eigvalsh(C)
        C=C[np.all(np.isfinite(eig),axis=1)&(eig[:,0]>1e-12*eig[:,-1])&(eig[:,0]>1e-15)]
        if not len(C):
            continue
        prep=model.prepare(C)
        r,h,_,_=model.kernels(C,C,diagonal=True,prep_b=prep)
        o,t,_,_=model.kernels(b,C,prep_b=prep)
        z=X.T@o
        residual=r-(z*z).sum(axis=0)
        safe=residual>2e-10
        if not safe.any(): continue
        rr=np.maximum(residual,1e-18)
        j=(c@t-E*(c@o))/np.sqrt(rr)
        D=(h-2*(z*(X.T@t)).sum(axis=0)+(ex[:,None]*z*z).sum(axis=0))/rr-E
        improvement=-2*j*j/(np.maximum(0,D)+np.sqrt(D*D+4*j*j)+1e-40)
        negative=D<0
        improvement[negative]=.5*(D[negative]-np.sqrt(D[negative]**2+4*j[negative]**2))
        k=np.argmin(np.where(safe,improvement,np.inf))
        b=np.concatenate((b,C[[k]]))
        S=np.block([[S,o[:,[k]]],[o[:,[k]].T,np.array([[r[k]]])]])
        H=np.block([[H,t[:,[k]]],[t[:,[k]].T,np.array([[h[k]]])]])
        if len(b) in sizes or idx==sizes[-1]-1:
            ladder.append(_summarize(model,b,S,H))
    assert len(ladder)>=2 and all(a['energy_upper']>=b['energy_upper']-3e-7 for a,b in zip(ladder,ladder[1:]))
    return {'group':group,'label':name(group),'basis_ladder':ladder,'seed':seed,
            'upper':min(r['dilated_energy_upper'] for r in ladder),
            'basis':b.tolist() if retain else None}


def job(task):
    definition,grp,sz=task
    cand,eta,setup,cs,ratio,axis=definition
    v,_=calibrated_portal(eta,F(cs),F(ratio),axis)
    mm=masses(setup)
    return (definition,ritz(grp,mm,v,sz,5807,retain=(grp==(2,3,4) or len(grp)>=4)))


def definitions(quick=False):
    base=[(cand,eta,TOY,c,'1',0) for cand,eta in CANDIDATES for c in ('0','.01','.5')]
    base += [('II_rank2_eta_0.5',.5,REAL,c,'1',0) for c in ('0','.01','.5')]
    base += [('II_rank2_eta_0.5',.5,REAL,'.01','.1',0)]
    base += [('II_rank2_eta_1',1.,TOY,'.5','1',1)]
    base += [('II_rank2_eta_0.5',.5,setup,'.5','1',0) for setup in (LIGHT,HEAVY)]
    return base[:3] if quick else base


def tasks(defs,quick=False):
    out=[]
    for d in defs:
        v,_=calibrated_portal(d[1],F(d[3]),F(d[4]),d[5])
        for n in (3,4,5):
            for g in combinations(ALL,n):
                if len(components(g,v))>1 and g!=ALL and g not in ((0,2,3,4),(1,2,3,4)):
                    continue
                # Zero uses exact factorization but is still directly trialled.
                size=((20,40) if quick else (24,48,72)) if n<5 else ((28,48) if quick else (40,76,112))
                out.append((d,g,size))
    # Main systems first, ensuring independently useful results early.
    return sorted(out,key=lambda t:(-len(t[1]),defs.index(t[0])))


def _ritz_upper(S,H,tol=3e-11):
    E,c,*_=_solve(S,H,tol)
    return E,c


def _factorized(group,mm,v,mana_raw):
    """Full component basis direct expectation, factorized cross Coulomb kernels."""
    ordinary=tuple(i for i in group if i<2)
    hcoord={}
    Mo=sum(float(mm[i]) for i in ordinary)
    masses_m=np.asarray(mm[2:],dtype=float)
    Mm=float(masses_m.sum())
    mu=Mo*Mm/(Mo+Mm)
    m=MixedCG((2,3,4),mm,v)
    bm=np.asarray(mana_raw['basis'])
    S,H,_,_=m.kernels(bm,bm)
    em,fm=_ritz_upper(S,H)
    Wm=(fm[:,None]*S*fm[None,:]).ravel()
    Wm/=Wm.sum()
    vol=np.linalg.inv(bm[:,None]+bm[None,:]).reshape(-1,2,2)
    if len(ordinary)==2:
        h=MixedCG(ordinary,mm,v)
        bh=np.geomspace(.015,25000.,27)[:,None,None]
        S,H,_,_=h.kernels(bh,bh)
        eh,fh=_ritz_upper(S,H)
        Wh=(fh[:,None]*S*fh[None,:]).ravel()
        Wh/=Wh.sum()
        vh=(1/(bh[:,None,0,0]+bh[None,:,0,0])).ravel()
        hcoord={0:float(mm[1])/Mo,1:-float(mm[0])/Mo}
    else:
        eh=0.;Wh=np.array([1.]);vh=np.array([0.]);hcoord={ordinary[0]:0.}
    mcoord=np.vstack((np.eye(2),np.zeros((1,2))))-masses_m[:2]/Mm
    h_r2=float(3*(Wh@vh))
    v_m=np.einsum('ai,nij,aj->an',mcoord,vol,mcoord)
    p_m={}
    for i,j in combinations((2,3,4),2):
        u=mcoord[i-2]-mcoord[j-2]
        p_m[NAMES[i]+NAMES[j]]=float(np.sqrt(3*(Wm@np.einsum('i,nij,j->n',u,vol,u))))
    selections=[]
    for width in (1.5,5.,40.,250.,2000.):
        vari=width**2/2
        cross=0.
        rms=p_m.copy()
        if len(ordinary)==2:
            rms['pe']=float(np.sqrt(h_r2))
        for i in ordinary:
            for j in (2,3,4):
                rsh=hcoord[i]**2*vh
                rsm=v_m[j-2]
                potential=float(v[i][j])
                if potential:
                    kernel=np.reciprocal(np.sqrt(vari+rsh[:,None]+rsm[None,:]))
                    cross+=potential*np.sqrt(2/np.pi)*float(Wh@kernel@Wm)
                rms[NAMES[i]+NAMES[j]]=float(np.sqrt(3*(vari+Wh@rsh+Wm@rsm)))
        free=3/(4*mu*width**2)
        selections.append({'width_parameter':width,'energy_product':em+eh+cross+free,
            'E_internal_same_basis':em+eh,'relative_kinetic_analytic':free,
            'cross_expectation':cross,'rms_com':float(np.sqrt(3*vari)),'rms_pairs':rms,
            'ordinary_component_Ritz':eh,'mana_component_Ritz':em})
    return selections


def _product_trials(group,mm,v,rough,mana_raw):
    """Direct normalized product trials plus correlation between both subsystems."""
    ordinary=tuple(i for i in group if i<2)
    if len(group)<4 or not ordinary or not all(i in group for i in (2,3,4)):
        return None
    mod=MixedCG(group,mm,v)
    pos={i:k for k,i in enumerate(group)}
    full_x=np.vstack((np.eye(len(group)-1),np.zeros((1,len(group)-1))))
    mana_x=np.array([full_x[pos[i]]-full_x[pos[4]] for i in (2,3)])
    w_o=np.array([float(mm[i]) for i in ordinary]); mo=w_o.sum()
    w_m=np.array([float(mm[i]) for i in (2,3,4)]); mmana=w_m.sum()
    R=w_o@full_x[[pos[i] for i in ordinary]]/mo - w_m@full_x[[pos[i] for i in (2,3,4)]]/mmana
    R2=np.outer(R,R)
    # Fix the component trial spaces before scanning the cluster separation.
    b_m=np.asarray(mana_raw['basis'])[:14]
    mcg=MixedCG((2,3,4),mm,v)
    S,H,_,_=mcg.kernels(b_m,b_m)
    em,fm=_ritz_upper(S,H)
    MB=mana_x.T@b_m@mana_x
    if len(ordinary)==2:
        hcg=MixedCG(ordinary,mm,v)
        bh=np.geomspace(.045,650.,13)[:,None,None]
        S,H,_,_=hcg.kernels(bh,bh)
        eh,fh=_ritz_upper(S,H)
        dx=full_x[pos[0]]-full_x[pos[1]]
        HB=bh*np.outer(dx,dx)
    else:
        eh=0.;fh=np.ones(1)
        HB=np.zeros((1,len(group)-1,len(group)-1))
    mu=mo*mmana/(mo+mmana)
    unshifted=(HB[:,None]+MB[None,:]).reshape(-1,len(group)-1,len(group)-1)
    coef=np.outer(fh,fm).ravel()
    rows=[]
    shapes=[]
    # 1/sqrt(exponent) in the normalized free relative coordinate, no trapping.
    for width in (1.5,5.,40.,250.):
        formed=unshifted + R2/width**2
        S,H,_,dist=mod.kernels(formed,formed,distances=True)
        norm=float(coef@S@coef)
        ep=float(coef@H@coef/norm)
        pp=np.mean([np.sqrt(max(0,float(coef@dist[...,i]@coef/norm))) for i,(a,b) in enumerate(mod.pairs)
                    if NAMES[group[a]] in 'pe' and NAMES[group[b]] in 'ABC'])
        free=3/(4*mu*width**2)
        rows.append({'width_parameter':width,'energy_product':ep,'E_internal_same_basis':eh+em,
                     'relative_kinetic_analytic':free,'cross_expectation':ep-eh-em-free,
                     'mean_intersector_pair_rms':float(pp)})
        if width==1.5 or width==250.:
            # Include the most heavily weighted members from both endpoints,
            # plus the independently selected genuinely mixed CG space.
            keep=np.argsort(-np.abs(coef))[:64]
            shapes.extend(formed[keep])
    if all(v[i][j]==0 for i in ordinary for j in (2,3,4)):
        assert max(abs(r['cross_expectation']) for r in rows)<5e-7
    aug=np.concatenate((np.asarray(rough['basis']),np.asarray(shapes)))
    S,H,_,_=mod.kernels(aug,aug)
    stat=_summarize(mod,aug,S,H)
    if stat['dilated_energy_upper']<=rough['upper']:
        C,over,hmat=aug,S,H
        scale=stat['dilation_scale']
    else:
        C=np.asarray(rough['basis'])
        over,hmat,_,_=mod.kernels(C,C)
        scale=rough['basis_ladder'][-1]['dilation_scale']
    _,f,*_= _solve(over,hmat)
    cov=np.linalg.inv(C[:,None]+C[None,:])
    r2=3*np.einsum('a,ijab,b->ij',R,cov,R)
    rms=float(np.sqrt(max(0.,f@(over*r2)@f))/max(1e-20,scale))
    factor=_factorized(group,mm,v,mana_raw)
    bestprod=min(factor,key=lambda r:r['energy_product'])
    union_upper=min(rough['upper'],stat['dilated_energy_upper'])
    product_wins=bestprod['energy_product']<union_upper
    candidate_rms=(stat['rms_pair_distance'] if stat['dilated_energy_upper']<=rough['upper']
                   else rough['basis_ladder'][-1]['rms_pair_distance'])
    return {'widths':factor,'explicit_short_basis_width_control':rows,'union_ritz':stat,
            'basis_upper':min(bestprod['energy_product'],union_upper),
            'selected_trial_family':'factorized_product' if product_wins else 'correlated_CG',
            'selected_rms_pairs':bestprod['rms_pairs'] if product_wins else candidate_rms,
            'intercluster_COM_rms_selected_trial':bestprod['rms_com'] if product_wins else rms,
            'note':'Widths are variational trial scales only; the Hamiltonian does not contain an external trap or fitted effective potential.'}


def _cert(group,mm,v):
    n=len(group)
    if n==1: return F(0),{'method':'exact_zero'}
    if n==2:
        i,j=group
        return dimer(v[i][j],mm[i],mm[j]),{'method':'exact_two_body_coulomb'}
    if not any(v[i][j]<0 for i,j in combinations(group,2)): return F(0),{'method':'nonnegative'}
    return optimize(group,mm,v,nsteps=1700)


def analysis(definition,raw):
    cand,eta,setup,cs,r,axis=definition
    mm=masses(setup)
    V,md=calibrated_portal(eta,F(cs),F(r),axis)
    group_order=[g for n in range(1,6) for g in combinations(ALL,n)]
    table={}; prods={}
    fac=(F(cs)==0)
    for g in group_order:
        pp=[p for p in breaks(g) if len(p)>1]
        cp=components(g,V)
        low,proof=_cert(g,mm,V)
        est=raw.get(g)
        exact_cluster=len(g)<=2
        if len(g)==1:
            hi=0.
        else:
            hi=min(sum(table[sub]['upper'] for sub in p) for p in pp)
            if exact_cluster: hi=float(low)
        trial_upper=est['upper'] if est else None
        ecc=None
        if est and g in ((0,2,3,4),(1,2,3,4),ALL):
            pr=_product_trials(g,mm,V,est,raw[(2,3,4)])
            prods[name(g)]=pr
            trial_upper=pr['basis_upper']
            ecc=pr['selected_rms_pairs']
        if est:
            hi=min(hi,trial_upper+1e-8*max(1.,abs(trial_upper)))
            if ecc is None:
                ecc=est['basis_ladder'][-1]['rms_pair_distance']
        if len(g)>2 and len(cp)>1:
            val=sum(F(table[sub]['lower_exact']) for sub in cp)
            if val>low:
                low=val
                proof={'method':'nonnegative_between_attraction_components','component_labels':list(map(name,cp))}
            hi=min(hi,sum(table[sub]['upper'] for sub in cp))
        assert float(low)<=hi+3e-9
        row={'label':name(g),'indices':g,'energy_upper':trial_upper,'upper':hi,'lower':float(low),'lower_exact':str(low),
             'proof':proof,'rms_pairs':ecc,'distinct_trial_solver_executed':est is not None,
             'basis_ladder':est['basis_ladder'] if est else None}
        if name(g) in prods:
            row['rms_intercluster_COM_separation_of_selection']=prods[name(g)]['intercluster_COM_rms_selected_trial']
            row['rms_is_not_equilibrium_without_binding']=True
            row['selected_trial_family']=prods[name(g)]['selected_trial_family']
        if est and 0 in g and 1 in g:
            assert 'pe' in ecc
            row['pe_rms_relative_to_isolated_H']=ecc['pe']/np.sqrt(3.)

        if len(g)>=3 and est:
            pps=[]
            for p in pp:
                ceiling=sum(table[s]['upper'] for s in p)
                floor=sum(F(table[s]['lower_exact']) for s in p)
                pps.append({'parts':list(map(name,p)),'upper':ceiling,'lower':float(floor),'lower_exact':str(floor)})
            mnlo=min(pps,key=lambda t:F(t['lower_exact']))
            mnhi=min(pps,key=lambda t:t['upper'])
            nominal=([name(tuple(i for i in g if i<2)), 'ABC'] if all(i in g for i in (2,3,4)) and g[0]<2 else None)
            row.update(threshold_lower=mnlo['lower'],threshold_upper=mnhi['upper'],lowest_lower_parts=mnlo['parts'],
                       lowest_upper_parts=mnhi['parts'],strict_gap_lower=mnlo['lower']-trial_upper,
                       strict_bound=trial_upper+1e-8*max(1,abs(trial_upper))<mnlo['lower'],
                       upper_only_gap_estimate=mnhi['upper']-trial_upper,partitions=pps,
                       nominated_unmixed_threshold=next((t for t in pps if sorted(t['parts'])==sorted(nominal)),None) if nominal else None,
                       zero_portal_exact_no_mixed_binding=bool(fac and g[0]<2 and g[-1]>=2))
        table[g]=row
    main=table[ALL]
    assert len(main['partitions'])==51
    if fac:
        assert not main['strict_bound']
    dimers=[]
    for i in (0,1):
        for j in (2,3,4):
            if V[i][j]<0:
                mu=mm[i]*mm[j]/(mm[i]+mm[j])
                energy=dimer(V[i][j],mm[i],mm[j])
                radius=1/(mu*abs(V[i][j]))
                dimers.append({'species':name((i,j)),'energy_exact':str(energy),'energy':float(energy),
                    'Coulomb_pair_factor_exact':str(V[i][j]),'reduced_mass':float(mu),
                    'bohr_radius':float(radius),'rms_radius':float(radius)*np.sqrt(3),
                    'net_ordinary_charge_units':1 if i==0 else -1,
                    'interpretation':'Exact isolated Coulomb bound dimer in the assumed Hamiltonian; charged, not a neutral mixed material or a calculated formation rate.'})
    return {'candidate':cand,'eta':eta,'mass_setup':setup,'portal_c':float(F(cs)),
            'confirmed_charged_mixed_dimers':dimers,
            'mana_to_ordinary_alpha_ratio':float(F(r)),'masses':list(map(float,mm)),'gauge':md,
            'systems':{name(i):table[i] for i in ((0,2,3,4),(1,2,3,4),ALL)}|{'ABC':table[(2,3,4)]},
            'direct_fragment_count':sum(1 for i in raw if len(i)<5),'fragment_intervals':[table[g] for g in group_order if len(g)<5],
            'products':prods}


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    def numpy_scalar(x):
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x).__name__)
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,default=numpy_scalar)+'\n')
    tmp.replace(path)


def plot(path, cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,layout='constrained')
    tags=[]
    for c in cases:
        q=c['systems']['peABC']
        tag={'I_rank1_matched':'I','II_rank2_eta_0.5':'II .5','II_rank2_eta_1':'II 1'}[c['candidate']]
        setup={TOY:'toy',REAL:'p/e',LIGHT:'light',HEAVY:'heavy'}[c['mass_setup']]
        if c['mana_to_ordinary_alpha_ratio']!=1: setup+=' a=.1'
        if c['gauge']['axis']: setup+=' X2'
        tags.append(f"{tag} {setup} / c={c['portal_c']:g}")
    xx=np.arange(len(cases))
    u=[c['systems']['peABC']['upper_only_gap_estimate'] for c in cases]
    l=[c['systems']['peABC']['strict_gap_lower'] for c in cases]
    axes[0].scatter(xx,u,label='Upper-to-upper numerical margin',s=28,color='#507ca7')
    axes[0].scatter(xx,l,label='Certified floor minus variational upper',s=28,color='#bf5844')
    axes[0].vlines(xx,l,u,color='0.8',lw=1)
    axes[0].axhline(0,color='.5',ls='--',lw=1)
    axes[0].set_ylabel('Threshold minus mixed energy')
    axes[0].legend()
    rr=[c['systems']['peABC']['rms_intercluster_COM_separation_of_selection'] for c in cases]
    axes[1].plot(xx,rr,'o',color='#288b61')
    axes[1].set_yscale('log')
    axes[1].set_ylabel('Relative COM RMS of Ritz trial')
    axes[1].set_xticks(xx,tags,rotation=50,ha='right')
    axes[1].grid(alpha=.2)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--quick',action='store_true')
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--ritz-only',action='store_true')
    a=p.parse_args()
    ds=definitions(a.quick)
    raw_file=a.root/OUT/'stage5_mixed_raw.json'
    summ_file=a.root/OUT/'stage5_mixed_summary.json'
    if a.reuse:
        raw=json.loads(raw_file.read_text())['rows']
    else:
        raw=[]
        tj=tasks(ds,a.quick)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for fut in as_completed([pool.submit(job,j) for j in tj]):
                d,r=fut.result()
                raw.append({'definition':d,'result':r})
                if r['label'] in ('peABC','ABC'):
                    print(d,r['label'],r['upper'],flush=True)
        raw.sort(key=lambda x:(ds.index(tuple(x['definition'])),len(x['result']['group']),x['result']['group']))
        save(raw_file,{'scope':'Ritz trial basis and exact-model inputs, prior data unchanged.', 'rows':raw})
    if a.ritz_only:return
    lookup={d:{} for d in ds}
    for q in raw:
        r=q['result']
        lookup[tuple(q['definition'])][tuple(r['group'])]=r
    results=[]
    for d in ds:
        row=analysis(d,lookup[d])
        results.append(row)
        q=row['systems']['peABC']
        print('summary',d,q['energy_upper'],q['threshold_lower'],q['threshold_upper'],q['strict_bound'],flush=True)
    plot(a.root/FIG,results)
    save(summ_file,{'units':'Energy m0*alpha_EM^2; length 1/(m0*alpha_EM), m0=mu_ep. Ordinary hydrogen energy = -0.5 exactly.',
        'method':'Five dynamical distinguishable-particle Coulomb Hamiltonian in internal coordinates. Fixed measured ordinary self Coulomb, bare mana-neutral ordinary currents, exact rational pair coefficients, no external trapping/stabilizing potentials.',
        'lower_bound':'Rational Hall--Post kinetic allocation incl tilted rank-one PSD, with exact dimer and nonnegative cross-component inequalities.',
        'upper_bound':'Finite Rayleigh--Ritz, segmented compact/product start, estimated numerical roundoff. Comparison of two uppers is not a binding certificate.',
        'limitations':'No scalar dynamics, natural capture, continuum width, physical fine-structure fit, or BO certification. Actual proton/electron mass ratio uses mu_ep as energy scale, with still-hypothetical mana masses and portal. No interacting mixed excited levels are computed.',
        'raw_source': (OUT/'stage5_mixed_raw.json').as_posix(),'figure':FIG.as_posix(),'cases':results})


if __name__=='__main__':
    main()
