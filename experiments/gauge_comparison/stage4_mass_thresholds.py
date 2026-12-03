"""Unequal-mass A2B2C2 fragment bounds and selected Rayleigh--Ritz estimates."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from .stage2_fragments import (
    FULL, _attraction_components, _prepare, _psd_exact, dimer, exact_model,
    expand, hall_post, label, partitions,
)
from .stage2_svm import run_case

MASS_GRID=(1,4,10,100)
CANDIDATES=(('I_rank1_matched',None),('II_rank2_eta_0.5',.5),('II_rank2_eta_1',1.))
HERE=Path('results/gauge_comparison/few_body')
STAGE3=HERE/'refined_thresholds.json'
HEX3=HERE/'neutral_hexamer.json'
RAW=HERE/'mass_ratio_raw_stage4.json'
HEAVY=HERE/'mass_ratio_heavy_raw_stage4.json'
RESTART=HERE/'mass_ratio_restarts_stage4.json'
THRESH=HERE/'refined_thresholds_stage4.json'
ANALYSIS=HERE/'mass_ratio_analysis.json'
FIGURE=Path('results/gauge_comparison/figures/stage4/mass_thresholds.png')


def certificate(species,masses,v,vectors):
    """Exactly verify the unequal-mass Hall--Post remainder and pair energy."""
    mp=tuple(F(masses[s]) for s in species)
    n=len(mp)
    pairs=[(i,j) for i,j in combinations(range(n),2) if v[species[i]][species[j]]<0]
    if len(vectors)!=len(pairs):
        raise ValueError('one vector per attractive pair required')
    if not pairs:
        return F(0),[]
    b=tuple(tuple(F(x) for x in z) for z in vectors)
    if any(len(z)!=n or sum(z)!=0 for z in b):
        raise ValueError('invalid COM vector')
    kin=[[F(i==j)/mp[i]+1/mp[-1] for j in range(n-1)] for i in range(n-1)]
    pd=tuple(tuple(z[k]-z[-1] for k in range(n-1)) for z in b)
    ok,piv=_psd_exact(kin,pd,[F(1)]*len(b))
    if not ok:
        raise ValueError('non-positive exact kinetic remainder')
    proj=[z[i]-z[j] for z,(i,j) in zip(b,pairs)]
    if any(x<=0 for x in proj):
        raise ValueError('nonpositive pair coefficient')
    val=-sum(v[species[i]][species[j]]**2/(2*p**2) for (i,j),p in zip(pairs,proj))
    return val,piv


def optimize(species,masses,v,nsteps=5000):
    f=(F(0),{'method':'nonnegative_hamiltonian'})
    n=len(species)
    mp=np.array([masses[s] for s in species],float)
    pairs=[(i,j) for i,j in combinations(range(n),2) if v[species[i]][species[j]]<0]
    if not pairs:
        return f
    baseline,basecert=hall_post(species,tuple(map(F,masses)),v)
    P=null_space(np.ones((1,n)))
    L=np.linalg.cholesky(P.T@np.diag(1/mp)@P)
    M=P@L
    identity=np.eye(n)
    raw=np.asarray([identity[i]-identity[j] for i,j in pairs])
    dirs=raw@M
    g=np.asarray([float(v[species[i]][species[j]])**2 for i,j in pairs])
    iw=np.asarray([np.sqrt(mp[i]*mp[j]/sum(mp))*(identity[i]/mp[i]-identity[j]/mp[j])
                   for i,j in pairs])
    base=np.linalg.solve(L,P.T@iw.T)
    def project(a):
        u,s,vt=np.linalg.svd(a,full_matrices=False)
        return (u*np.minimum(s,1.))@vt
    def proj(a): return np.einsum('ed,de->e',dirs,a)
    def obj(a):
        pp=proj(a)
        return float(np.sum(g/(2*pp**2))) if pp.min()>0 else np.inf
    X=project(base); Y=X.copy(); best=X
    fbest=fx=obj(X); momentum=1.; step=.01
    for k in range(nsteps):
        pr=proj(Y)
        if pr.min()<=0:
            Y=X; pr=proj(Y); momentum=1.
        fy=obj(Y); grad=-dirs.T*(g/pr**3)[None,:]
        for j in range(35):
            Z=project(Y-step*grad)
            z=Z-Y; fz=obj(Z)
            if fz<=fy+np.sum(grad*z)+np.sum(z*z)/(2*step)+1e-11:
                break
            step*=.5
        else:
            break
        if fz<fbest:
            fbest,best=fz,Z.copy()
        q=(1+np.sqrt(1+4*momentum**2))/2
        if np.sum((Y-Z)*(Z-X))>0 or fz>fx+1e-10:
            q=1.
        Y=Z+((momentum-1)/q*(Z-X) if q>1 else 0.)
        if k>100 and np.linalg.norm(Z-X)<2e-10 and abs(fz-fx)<1e-10:
            break
        X,fx,momentum=Z,fz,q
        step=min(.08,step*1.03)
    B=(M@best).T
    for shrink in (0.99999999,.999999,.9999):
        vec=[]
        for z in B:
            c=tuple(F(round(t*shrink*10**11),10**11) for t in z[:-1])
            vec.append((*c,-sum(c)))
        try:
            val,piv=certificate(species,masses,v,vec)
        except ValueError:
            continue
        if val>baseline:
            return val,{'method':'tilted-rank-one-rational-LDL','allocation_vectors':[list(map(str,z)) for z in vec],
                         'pair_indices':[list(p) for p in pairs],'exact_LDL_pivots':list(map(str,piv)),
                         'retained_comparison_lower':float(baseline),'optimizer_iterations':k+1}
        break
    return baseline,basecert


def _ritz(job):
    cand,eta,ma,c,seed,sizes,batch,*options=job
    compact=bool(options and options[0])
    _,v,_=exact_model(eta)
    # Only the proposal pool changes; use this to detect diffuse-state trapping.
    from . import stage2_svm
    old_template=stage2_svm._templates
    if compact:
        stage2_svm._templates=lambda model:[t for t in old_template(model) if t[0]=='compact']
    try:
        row=run_case(expand(c),[ma,1.,1.],np.asarray(v,dtype=float),seed=seed,sizes=sizes,
                     trial_batch=batch,optimized_topologies=5)
    finally:
        stage2_svm._templates=old_template
    return {'candidate':cand,'eta':eta,'m_A_over_m_B':ma,'counts':c,
            'seed':seed,'trial_batch':batch,'compact_proposals_only':compact,'upper_raw':row['best_dilated_upper'],
            'basis_ladder':row['basis_ladder']}


def jobs(frag_sizes,hex_sizes,extended=False):
    out=[]
    for cand,eta in CANDIDATES:
        for ma in MASS_GRID:
            _,v,_,_,canon,reps=_prepare(cand,eta,(F(ma),F(1),F(1)))
            out.append((cand,eta,ma,FULL,4711,hex_sizes,28))
            if ma==1 and not extended:
                continue
            # Cover every connected five-/four-body option, 2ABC, and any
            # connected alternative 3+3. Disconnected pieces are resolved
            # analytically into smaller components.
            for c in reps:
                if sum(c)>=3 and len(_attraction_components(expand(c),v))==1:
                    out.append((cand,eta,ma,c,5407,frag_sizes,22))
    return out


def _partition_compare(cand,eta,ma,results,oldrow,oldhex):
    m=(F(ma),F(1),F(1))
    charges,v,_,frags,canon,reps=_prepare(cand,eta,m)
    from_old={tuple(r['counts']):r for r in oldrow['fragments']} if ma==1 else {}
    opt={c:optimize(expand(c),m,v) for c in reps if sum(c)>2}
    by={}
    for c in frags:
        n=sum(c); s=expand(c); rep=canon(c)
        charge=[sum(c[j]*charges[j][i] for j in range(3)) for i in range(len(charges[0]))]
        old=from_old.get(c)
        pp=partitions(c)
        children_l=min((sum(by[z]['lo'] for z in p) for p in pp),default=None)
        children_h=min((sum(by[z]['hi'] for z in p) for p in pp),default=None)
        trial=results.get((cand,ma,rep))
        if n==1:
            L=F(0); U=0.; proof={'method':'exact_free_particle'}
        elif n==2:
            i,j=s
            L=dimer(v[i][j],m[i],m[j]); U=float(L); proof={'method':'exact_hydrogenic_or_zero'}
        else:
            L,proof=opt[rep]
            U=children_h
            if trial:
                raw=trial['upper_raw']
                U=min(U,raw+1e-8*max(1.,abs(raw)))
            if old:
                prev=F(old['energy_lower_exact'])
                if prev>L:
                    L=prev
                    proof={'method':'retained_stage3_certificate'}
                U=min(U,old['energy_upper'])
            sub=_attraction_components(s,v)
            if len(sub)>1:
                geom_l=sum(by[z]['lo'] for z in sub)
                U=min(U,sum(by[z]['hi'] for z in sub))
                if geom_l>L:
                    L=geom_l
                    proof={'method':'attraction-components-sum','component_counts':sub}
        assert float(L)<=U+1e-8, (c,L,U)
        by[c]={'lo':L,'hi':float(U),'row':{'label':label(c),'counts':c,'charge':charge,
              'symmetry_representative':rep,'lower':float(L),'lower_exact':str(L),'upper':U,
              'proof':proof,'explicit_ritz':trial is not None,
              'cluster_below_own_breakup_proven':bool(children_l is not None and U<float(children_l)),
              'own_breakup_lower':float(children_l) if children_l is not None else None,
              'own_breakup_upper':children_h,'ritz_raw':trial['upper_raw'] if trial else None}}
    rows=[]
    for p in partitions(FULL):
        l=sum(by[c]['lo'] for c in p)
        u=sum(by[c]['hi'] for c in p)
        assert float(l)<=u+1e-8 and tuple(map(sum,zip(*p)))==FULL
        rows.append({'parts':list(map(label,p)),'counts':p,'lower':float(l),'lower_exact':str(l),'upper':u,
            'charged':any(any(by[c]['row']['charge']) for c in p),
            'route':'+'.join(map(str,sorted(map(sum,p),reverse=True)))})
    assert len(rows)==65
    def summarize(rr):
        lo=min(rr,key=lambda r:F(r['lower_exact']))
        hi=min(rr,key=lambda r:r['upper'])
        return {'lower':lo['lower'],'lower_exact':lo['lower_exact'],'lower_parts':lo['parts'],
                'upper':hi['upper'],'upper_parts':hi['parts']}
    channels={'all':summarize(rows),'charged':summarize([r for r in rows if r['charged']]),
              'neutral':summarize([r for r in rows if not r['charged']])}
    channels.update({k:summarize([r for r in rows if r['route']==k]) for k in sorted({r['route'] for r in rows})})
    channels['ABC+ABC']=summarize([r for r in rows if r['counts']==((1,1,1),(1,1,1))])
    six=results[cand,ma,FULL]
    raw=six['upper_raw']
    chosen='stage4'
    if ma==1 and oldhex<raw:
        chosen='stage2'; raw=oldhex
    upper=raw+1e-8*max(1.,abs(raw))
    return {'candidate':cand,'eta':eta,'m_A_over_m_B':ma,'masses':m,'fragments':[v['row'] for v in by.values()],
            'partitions':rows,'channels':channels,'hexamer_upper':upper,'hexamer_upper_source':chosen,
            'hexamer_ritz_ladder':six['basis_ladder'],
            'hexamer_selected_stage4_seed':six['seed'],'hexamer_stage4_use_compact_proposals_only':six.get('compact_proposals_only',False),
            'gap_lower_from_rational_threshold':channels['all']['lower']-upper,
            'numerical_margin_to_threshold_upper':channels['all']['upper']-upper,
            'numerical_margin_to_charged_upper':channels['charged']['upper']-upper,
            'margin_vs_two_neutral_trimer_upper':channels['ABC+ABC']['upper']-upper,
            'stability_certified':upper<channels['all']['lower']}


def _json(root,path,data):
    path=root/path
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def _plot(root,cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4.2),layout='constrained')
    labels=['I','II eta=0.5','II eta=1']
    for (cand,_),pretty,col in zip(CANDIDATES,labels,['#be5030','#2b7953','#3b66a5']):
        rows=[r for r in cases if r['candidate']==cand]
        mass=[r['m_A_over_m_B'] for r in rows]
        m1=[r['numerical_margin_to_threshold_upper'] for r in rows]
        m2=[r['charged_upper']-r['hexamer_upper'] for r in rows]
        floor=[r['gap_lower_from_rational_threshold'] for r in rows]
        for ax,val in zip(axes,(m1,m2,floor)):
            ax.plot(mass,val,'o-',label=pretty,color=col)
    for ax,title in zip(axes,('All-route upper margin','Charged-route upper margin','Rigorous gap lower bound')):
        ax.axhline(0,color='0.5',lw=1,ls='--')
        ax.set_xscale('log')
        ax.set_xticks(MASS_GRID, [str(m) for m in MASS_GRID])
        ax.set_xlabel('m_A / m_B')
        ax.set_title(title)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Threshold estimate minus hexamer upper')
    axes[1].set_ylabel('Threshold estimate minus hexamer upper')
    axes[2].set_ylabel('Certified threshold floor minus hexamer upper')
    axes[0].legend()
    path=root/FIGURE
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def run(root,workers,frag_sizes,hex_sizes,*,reuse=False,extended=False,heavy=False,restart=False):
    root=Path(root)
    alljobs=jobs(frag_sizes,hex_sizes,extended)
    if reuse:
        raw=json.loads((root/RAW).read_text())['jobs']
        want={(j[0],j[2],j[3],j[4],j[5][-1]) for j in alljobs}
        got={(r['candidate'],r['m_A_over_m_B'],tuple(r['counts']),r['seed'],r['basis_ladder'][-1]['basis_size']) for r in raw}
        assert want==got
    else:
        raw=[]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for task in as_completed([pool.submit(_ritz,j) for j in alljobs]):
                r=task.result()
                raw.append(r)
                print(r['candidate'],r['m_A_over_m_B'],label(r['counts']),r['upper_raw'],flush=True)
        raw.sort(key=lambda r:(r['candidate'],r['m_A_over_m_B'],sum(r['counts']),r['counts']))
        _json(root,RAW,{'method':'Symmetric correlated Gaussian Ritz ladder; independent seeds vs prior equal-mass studies.',
                        'jobs':raw})
    if heavy:
        req=[('I_rank1_matched',None,ma,FULL,4711,tuple(sorted(set(hex_sizes+(160,224,280)))),28)
             for ma in (10,100)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            extra=[]
            for top in as_completed([pool.submit(_ritz,z) for z in req]):
                rr=top.result()
                extra.append(rr)
                print('heavy refinement',rr['candidate'],rr['m_A_over_m_B'],rr['upper_raw'],flush=True)
        extra.sort(key=lambda x:x['m_A_over_m_B'])
        _json(root,HEAVY,{'method':'Nested rank-I six-body heavy-mass refinement', 'jobs':extra})
    if restart:
        req=[('I_rank1_matched',None,10,FULL,seed,(72,108,160,224,280),30,compact)
             for seed,compact in ((329,True),(1171,False))]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            reruns=[]
            for top in as_completed([pool.submit(_ritz,z) for z in req]):
                rr=top.result()
                reruns.append(rr)
                print('mA=10 restart',rr['seed'],rr['compact_proposals_only'],rr['upper_raw'],flush=True)
        reruns.sort(key=lambda x:x['seed'])
        _json(root,RESTART,{'method':'Independent proposal starts without changing Hamiltonian','jobs':reruns})
    reruns=json.loads((root/RESTART).read_text())['jobs'] if (root/RESTART).is_file() else []
    extra=json.loads((root/HEAVY).read_text())['jobs'] if (root/HEAVY).is_file() else []
    stage3={x['candidate']:x for x in json.loads((root/STAGE3).read_text())['cases']}
    hexes=json.loads((root/HEX3).read_text())['cases']
    results={(r['candidate'],r['m_A_over_m_B'],tuple(r['counts'])):r for r in raw}
    for r in extra:
        key=(r['candidate'],r['m_A_over_m_B'],tuple(r['counts']))
        baseline=results[key]
        oldlast=baseline['basis_ladder'][-1]
        newold=next(step for step in r['basis_ladder'] if step['basis_size']==oldlast['basis_size'])
        assert abs(newold['energy_upper']-oldlast['energy_upper'])<1e-7
        assert r['upper_raw']<=baseline['upper_raw']+1e-7
        results[key]=r
    for r in reruns:
        key=(r['candidate'],r['m_A_over_m_B'],tuple(r['counts']))
        if r['upper_raw']<results[key]['upper_raw']:
            results[key]=r
    cases=[]
    for cand,eta in CANDIDATES:
        oldhex=min(x['best_dilated_upper'] for x in hexes if x['candidate']==cand and x['masses_by_species']==[1.,1.,1.])
        for ma in MASS_GRID:
            r=_partition_compare(cand,eta,ma,results,stage3[cand],oldhex)
            r['masses']=list(map(float,r['masses']))
            cases.append(r)
            print('bracket',cand,ma,r['channels']['all'],r['hexamer_upper'],flush=True)
    _json(root,THRESH,{'definition':'65 proper partitions per candidate and mass point. Energies measured in m0 alpha0^2 with m0=m_B=m_C fixed.',
                     'threshold_lower':'Exact Coulomb dimer, same Hamiltonian nonnegative components, rational kinetic remainder LDL; min over all certified route floors.',
                     'threshold_upper':'Best reported variational/fragment upper, using same Coulomb coefficients on all mass points. Neither an exact threshold nor a stability proof.',
                     'atom_numbers_fixed':'A2B2C2; each species label and charge conserved across breakup.',
                     'mass_grid':MASS_GRID,'cases':cases})
    diagnostics=[]
    for c in cases:
        six=c['hexamer_ritz_ladder']
        a={'candidate':c['candidate'],'m_A_over_m_B':c['m_A_over_m_B'],
           'hexamer_upper':c['hexamer_upper'],'threshold_lower':c['channels']['all']['lower'],
           'threshold_upper':c['channels']['all']['upper'],'lowest_estimated_parts':c['channels']['all']['upper_parts'],
           'charged_upper':c['channels']['charged']['upper'],'charged_parts':c['channels']['charged']['upper_parts'],
           'five_plus_one_upper':c['channels']['5+1']['upper'],'four_plus_two_upper':c['channels']['4+2']['upper'],
           'two_neutral_trimers_upper':c['channels']['ABC+ABC']['upper'],
           'gap_lower_from_rational_threshold':c['gap_lower_from_rational_threshold'],
           'numerical_margin_to_threshold_upper':c['numerical_margin_to_threshold_upper'],
           'stability_certified':c['stability_certified'],'hexamer_last_rung_delta':six[-1]['energy_upper']-six[-2]['energy_upper'],
           'hexamer_rms_species_pair_distance':six[-1]['rms_species_pair_distance']}
        diagnostics.append(a)
    _plot(root,diagnostics)
    _json(root,ANALYSIS,{'masses':'A varied; B,C fixed. Neither infinite-mass nor continuum limit inferred from m_A=100.',
                         'scope':'Only A-2/A-5: no assumption that the lowest numerical upper identifies the rigorous dissociation channel.',
                         'case_source':THRESH.as_posix(),'raw_source':RAW.as_posix(),
                         'heavy_source':HEAVY.as_posix() if extra else None,
                         'restart_source':RESTART.as_posix() if reruns else None,'figure':FIGURE.as_posix(),'cases':diagnostics})
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--frag-sizes',type=int,nargs='+',default=(36,64,96))
    p.add_argument('--hex-sizes',type=int,nargs='+',default=(40,72,108))
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--extended',action='store_true',help='Run all equal-mass fragments again')
    p.add_argument('--refine-heavy-I', action='store_true', help='Add 160/224/280 basis rungs for rank-I mass 10 and 100')
    p.add_argument('--restart-I-10',action='store_true',help='Try additional compact/unrestricted rank-I mass 10 starts')
    opt=p.parse_args()
    run(opt.root,opt.workers,tuple(opt.frag_sizes),tuple(opt.hex_sizes),reuse=opt.reuse,extended=opt.extended,heavy=opt.refine_heavy_I,restart=opt.restart_I_10)


if __name__=='__main__':
    main()
