"""Assemble and validate cross-arm Stage IV comparisons (no solver rerun)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

ROOT=Path('results/gauge_comparison')


def compile_summary(root):
    def read(name):
        return json.loads((root/name).read_text())
    mass=read('few_body/mass_ratio_analysis.json')
    all_routes=read('few_body/refined_thresholds_stage4.json')
    agg=read('many_body/cluster_competition.json')
    aggregation_audit=read('many_body/fermionic_aggregation.json')['audit']
    old=read('summary_stage2.json')
    e3={r['candidate']:r['trimer_e3'] for r in old['cases']}
    e6={r['candidate']:r['hexamer_upper'] for r in mass['cases'] if r['m_A_over_m_B']==1}
    e3_best={}
    for r in mass['cases']:
        if r['m_A_over_m_B']==1:
            e3_best[r['candidate']]=min(e3[r['candidate']],r['two_neutral_trimers_upper']/2)
    ans=[]
    for r in agg['rows']:
        a=r['candidate']
        n=r['n']
        opts=[r[k] for k in ('compact','partially_clustered','separated_finite_guide') if r[k]]
        b=min(opts,key=lambda x:x['energy'])
        ref_neutral=n//3*e3_best[a]
        ref_larger=ref_neutral if n==6 else min(ref_neutral,n//6*e6[a]+(n%6)//3*e3_best[a])
        audits=[]
        for phase in sorted({x['phase'] for x in aggregation_audit if x['candidate']==a and x['n']==n and x['sector']==r['sector']}):
            subset=[x for x in aggregation_audit if x['candidate']==a and x['n']==n and x['sector']==r['sector'] and x['phase']==phase]
            avg=float(np.mean([x['energy'] for x in subset]))
            audits.append(dict(phase=phase,energy_estimate=avg,seed_energies=[x['energy'] for x in subset],
                               energy_minus_neutral_Ritz_reference=avg-ref_neutral,
                               energy_minus_stronger_reference=avg-ref_larger))
        ans.append(dict(candidate=a,n=n,sector=r['sector'],best_sampled_family=b['family'],audits=audits,
                        best_sampled_energy=b['energy'],empirical_energy_envelope=b['empirical_envelope'],
                        best_sampled_R=b['rms_radius'],n_over_3_times_trimer_Ritz_upper=ref_neutral,
                        stronger_available_spin_compatible_fragment_trial_reference=ref_larger,
                        best_energy_minus_trimer_reference=b['energy']-ref_neutral,
                        best_energy_minus_stronger_fragment_reference=b['energy']-ref_larger,
                        warning='Differences of trial estimates, not rigorous threshold brackets. 6-body singlet fragments are spin-compatible in these total-population sectors.'))
    control={}
    for f in ('symmetry_breaking_response','selective_control',
              'reversible_transitions','radiative_lifetimes'):
        name='emergent_properties/'+f+'.json'
        result=read(name)
        control[f]=dict(file=name,top_level_keys=list(result))
    vec=read('portals/kinetic_mixing.json')
    radial=read('portals/ordinary_matter_binding.json')['radial_cases']
    ranks=read('portals/interaction_response.json')
    assert len(mass['cases'])==len(all_routes['cases'])==12
    assert max(abs(r['neutral_ABC_monopole']) for r in vec['rows'])<1e-12
    assert all(r['threshold_lower']<=r['threshold_upper'] for r in mass['cases'])
    assert all(not r['stability_certified'] for r in mass['cases'])
    assert all(r['best_energy_minus_stronger_fragment_reference']>=r['best_energy_minus_trimer_reference']-1e-12 for r in ans)
    return dict(stage=4,previous_stages_untouched=True,physical_constants_adopted=False,portal_adopted=False,
        environment=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
                         platform=platform.platform()),
        few_body_mass_cases=mass['cases'],aggregation_comparison=ans,control=control,
        portals=dict(vector_parameter_points=len(vec['rows']),
                     neutral_monopole_max_abs=max(abs(r['neutral_ABC_monopole']) for r in vec['rows']),
                     two_body_toy_critical_lambda={r['profile']:r['threshold'][-1]['lambda_zero_slope'] for r in radial},
                     response_rank_demonstrators={r['label']:r['rank'] for r in ranks['rows']}),
        open_gates=['fermionic self-binding at thermodynamic scale and EOS',
                    'rigorous stability against all hexamer breakups',
                    'naturally formed ordinary matter/mana composites and capture rates',
                    'observability with pre-modern technology at one consistent coupling point',
                    'measured total radiative lifetimes and extractable field energy',
                    'complete ionization continuum and fully dynamical driving field',
                    'independent control of four ordinary interactions'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    a=p.parse_args()
    (a.root/'summary_stage4.json').write_text(json.dumps(compile_summary(a.root),indent=2,allow_nan=False)+'\n')
