"""Verified cross-arm summary; regenerate after the Stage V solvers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import scipy

ROOT=Path('results/gauge_comparison')


def build(root):
    def read(name):
        return json.loads((root/name).read_text())
    chain=read('portals/stage5_portal_chain.json')['runs']
    sources=read('emergent_properties/stage5_state_sources.json')
    mixed=read('portals/stage5_mixed_summary.json')['cases']
    cap=read('portals/stage5_capture.json')['actual_mixed_entrance_audit']
    mat=read('portals/stage5_accessible_response.json')
    core={}
    for r in sources['cases']:
        if r['seed']==329 and np.allclose(r['mass_by_species'],[1,1,1]):
            core[r['candidate']]=dict(singular_values=r['bright_source_singular_values'],
                source_differences=r['bright_source_difference_matrix'],
                Ritz_energies=r['three_level']['energies'])
    choices={}
    for k,r in chain.items():
        if not k.startswith('jacobian'):
            choices[k]={'target_population':r['held_mana_target_population'],
                'clock_change':r['hold_minus_initial']['clock_near_over_far'],
                'final_ground_population':r['final']['p_mana'][0],
                'work_residual':r['max_energy_work_residual'],
                'final_postpulse_field_excess':r['final']['field_excess_above_instantaneous_static']}
    assert len(mixed)==16 and all(len(i['systems']['peABC']['partitions'])==51 for i in mixed)
    assert max(abs(choices[k]['clock_change']) for k in ('II1/no_drive','II1/no_mana_scalar'))<1e-10
    assert choices['II1/channel0_opposed_Wilson_projection']['clock_change']<0
    assert choices['II1/channel1_opposed_Wilson_projection']['clock_change']>0
    assert not cap['capture_rates_available']
    return dict(stage=5, environment=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__),
        pure_mana_model_changed=False,portal_adopted=False,core_Ritz_source_results=core,
        chain_results=choices,leading_output_rank=int(np.sum(np.asarray(mat['first_order_singular_values'])>1e-12)),
        mixed_results=[dict(candidate=i['candidate'],mass_setup=i['mass_setup'],c=i['portal_c'],
          strict_proof=i['systems']['peABC']['strict_bound'],
          threshold_lower=i['systems']['peABC']['threshold_lower'],
          threshold_upper=i['systems']['peABC']['threshold_upper'],
          selected_family=i['systems']['peABC']['selected_trial_family'],
          five_body_trial_energy=i['systems']['peABC']['energy_upper']) for i in mixed],
        charged_mixed_trimer_binding_examples=[
          dict(candidate=i['candidate'],mass_setup=i['mass_setup'],c=i['portal_c'],
               fragment=f['label'],gap_lower=f['strict_gap_lower']) for i in mixed
               for f in i['fragment_intervals'] if f.get('strict_bound') and
               ('p' in f['label'] or 'e' in f['label'])],
        actual_composite_mixed_capture_audit_row_count=len(cap['cases']),
        actual_composite_mixed_capture_rate_available=False,
        free_charged_mixed_Coulomb_dimer_E1_positive_control='Computed in portals/stage5_capture.json; not a neutral-composite capture rate.',
        unverified=['UV matching and scalar mass naturalness','finite-recoil free-system causal chain',
          'absolute clock effects in real units','scalar radiation rates of actual mana triplets',
          'stable ordinary-mana matter and formation rates','natural abundance and visible macroscopic effect',
          'independent control of multiple ordinary forces'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    a=p.parse_args()
    (a.root/'summary_stage5.json').write_text(json.dumps(build(a.root),indent=2,allow_nan=False)+'\n')
