"""Combine Stage III computed datasets and draw summary figures."""
from __future__ import annotations

import json
import platform
from pathlib import Path
import sys
import numpy as np
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('results/gauge_comparison')
LABELS=['I','II (0.25)','II (0.5)','II (1)','II (2)']


def read(name):
    return json.loads((ROOT/name).read_text())


def key(s):
    return s.replace('p','.')


def sectors(vmc):
    out=[]
    for c,n,s in dict.fromkeys((r['candidate'],r['n_particles'],r['sector']) for r in vmc['production']):
        rr=[r for r in vmc['production'] if (r['candidate'],r['n_particles'],r['sector'])==(c,n,s)]
        out.append(dict(candidate=c,N=n,sector=s,
                        E=float(np.mean([r['energy'] for r in rr])),
                        seed_span=[min(r['energy'] for r in rr),max(r['energy'] for r in rr)],
                        largest_block_stderr=max(r['block_stderr'] for r in rr),
                        R_rms=float(np.mean([r['rms_radius'] for r in rr])),
                        accepted_fraction=[min(r['acceptance'] for r in rr),max(r['acceptance'] for r in rr)],
                        sampling='3 independent production seeds, mean and min-max; no variational bias estimate'))
    return out


def plot(cases, stat):
    dest=ROOT/'figures'
    style={
        'boson_or_distinguishable':('Bosonic or distinguishable','o'),
        'spin_1_2_min_polarization':('Spin-1/2, low polarization','s'),
        'spin_1_2_fully_polarized':('Spin-1/2, fully polarized','^'),
        'A_bosonic_BC_spin_1_2_min_polarization':('A bosonic, B/C fermionic','D'),
    }
    fig,axs=plt.subplots(2,3,figsize=(12,6),layout='constrained',sharex=True)
    for j,(ax,ra,what) in enumerate(zip(axs[0],axs[1],(0,2,3))):
        cs=cases[what]
        for kind,(label,fmt) in style.items():
            ss=sorted([s for s in stat if key(s['candidate'])==cs['candidate'] and s['sector']==kind],key=lambda x:x['N'])
            n=np.array([s['N'] for s in ss])
            e=np.array([s['E'] for s in ss])/n
            b=np.array([s['seed_span'] for s in ss])/n[:,None]
            ax.errorbar(n,e,yerr=[e-b[:,0],b[:,1]-e],fmt=fmt+'-',lw=1,label=label)
            ra.plot(n,[s['R_rms'] for s in ss],fmt+'-',lw=1)
        ax.set_title(LABELS[what])
        for a in [ax,ra]:
            a.grid(alpha=.2)
        ra.set_xlabel('Particle count N')
        ra.set_xticks([6,9,12])
        if not j:
            ax.set_ylabel('VMC energy per particle')
            ra.set_ylabel('Intrinsic RMS radius')
            ax.legend(fontsize=7)
    fig.suptitle('Compact trial states only; differences are not ground-state gaps')
    fig.savefig(dest/'stage3_statistics.png',dpi=170); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained')
    for i,(case,tag) in enumerate(zip(cases,LABELS)):
        p=case['breakup']
        ax.plot([p['threshold_lower'],p['threshold_upper']],[i,i],lw=3,color='tab:blue',
                label='Refined interval' if i==0 else None)
        ax.scatter(p['stage2_threshold_lower'],i,marker='|',s=150,color='0.55', label='Stage II lower' if i==0 else None)
        ax.scatter(p['hexamer_stage2_upper'],i,marker='D',s=36,color='tab:red',zorder=5,label='Six-body Ritz upper' if i==0 else None)
    ax.set_yticks(range(5),LABELS)
    ax.set_xlabel('Energy (dimensionless)')
    ax.set_title('All 65 breakup routes: no rigorous six-body binding certificate')
    ax.legend(loc='upper left')
    ax.grid(axis='x',alpha=.18)
    fig.savefig(dest/'stage3_thresholds.png',dpi=170); plt.close(fig)


def main():
    s2=read('summary_stage2.json')
    frag=read('few_body/refined_thresholds.json')
    scaling=read('many_body/cluster_scaling.json')
    structure=read('many_body/structural_correlations.json')
    stats=sectors(read('many_body/statistics_vmc.json'))
    plan=read('many_body/bosonic_high_density_model.json')
    response=read('emergent_properties/static_response.json')
    collec=read('emergent_properties/collective_modes.json')['rows']
    storage=read('emergent_properties/energy_storage.json')['rows']
    cases=[]
    for a,b in zip(frag['cases'],s2['cases']):
        c=key(a['candidate'])
        assert c==key(b['candidate']) and len(a['partitions'])==65
        ss=sorted([r for r in scaling['scaling'] if key(r['candidate'])==c],key=lambda x:x['n'])
        rr=[r for r in structure['datasets'] if key(r['candidate'])==c and r['kind']=='reference']
        kinds={r['n'] for r in rr if r['minimum_cost_trimer_matching'] and isinstance(
            r['minimum_cost_trimer_matching'].get('mean_within_triplet_pair_rms'), (int,float))}
        match={n:float(np.mean([r['minimum_cost_trimer_matching']['mean_within_triplet_pair_rms']
                                for r in rr if r['n']==n])) for n in sorted(kinds)}
        g=next(x for x in plan['candidates'] if key(x['candidate'])==c)
        br=next(x for x in collec if key(x['candidate'])==c)
        all_static={}
        for st in response['cases']:
            if st['n'] in (3,6) and key(st['candidate'])==c:
                all_static.setdefault(st['n'],[]).append(st['ladder'][-1]['alpha_eigenvalues'])
        normalizations={}
        for name,entry in b['normalizations'].items():
            f=entry['coupling_factor']
            normalizations[name]=dict(coulomb_scale=f,
              trimer_internal_energy=b['trimer_e3']*f*f,
              static_susceptibility_eigenvalues_seedwise={
                  n:(np.asarray(vals)/f**3).tolist() for n,vals in all_static.items()},
              cluster_values=[dict(N=r['n'],is_exploratory_pilot=r['n']>12,
                   energy_per_particle=r['energy_per_particle']*f*f,rms_radius=r['rms_radius_mixed']/f)
                   for r in ss])
        cases.append(dict(candidate=c,stage2_energy_trimer=b['trimer_e3'],
                          normalizations=normalizations,
                          numerical_static_R6=br['static_R6'],
                          certified_bound_ABC_transitions=[
                              dict(Ritz_gap=r['gap_Ritz'], oscillator_weight=r['oscillator_weight'])
                              for r in storage if key(r['candidate'])==c and r['composition']=='ABC'],
                          breakup={**{k:a[k] for k in ['threshold_lower','threshold_upper','threshold_upper_parts',
                                'lowest_charged_upper','lowest_charged_upper_parts','hexamer_stage2_upper',
                                'numerical_margin_to_threshold_upper','rigorous_stability_certified']},
                                'stage2_threshold_lower':b['threshold_rigorous_lower']},
                          cluster=[{k:r[k] for k in ['n','energy_mixed','energy_per_particle','rms_radius_mixed','energy_envelope']} | {'is_exploratory_pilot':r['n']>12}
                                   for r in ss], matching_R_pair=match,
                          approximate_bosonic_negative_correlation_coefficient=
                            g['bulk_quadratic_correlation_energy_per_particle_minus_c_times_rho_quarter']))
    out=dict(stage=3,status='completed_requested_numerical_studies_with_explicit_unverified_gates',
             previous_stage_unchanged=True,final_model_selected=False,
             model=dict(equal_species_masses=True,geometry='free space 3D, Coulomb, exact charge labels, no portals',normalization='peak pair attraction = 3'),
             environmental_versions=dict(python=sys.version.split()[0],numpy=np.__version__,
                scipy=scipy.__version__,matplotlib=matplotlib.__version__,platform=platform.platform()),
             cases=cases,fermion_and_boson_variational_monte_carlo=stats,
             files=sorted(str(path.relative_to(ROOT)) for path in ROOT.rglob('*.json')
                          if path.name in ('refined_thresholds.json','refinement_trials.json','charged_fragment_dmc.json',
                                           'cluster_scaling.json','structural_correlations.json','cluster_dmc_raw.json',
                                           'statistics_comparison.json','statistics_vmc.json','statistics_vmc_audit.json','bosonic_high_density_model.json',
                                           'static_response.json','dynamic_response.json','collective_modes.json',
                                           'energy_storage.json','nonlinear_response.json')),
             strict_unverified=['all-channel finite multibody stability','bulk free-space equilibrium density and EOS',
                 'molecular hierarchy and metastable structural isomers','macroscopic selective control',
                 'thermodynamic limit of these bosonic models','relativistic extension and portals'])
    plot(cases,stats)
    (ROOT/'summary_stage3.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
