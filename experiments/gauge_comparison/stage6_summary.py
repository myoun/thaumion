"""Integrate recorded Stage VI results without modifying any upstream artifacts."""
from pathlib import Path
import json

ROOT = Path('results/gauge_comparison')


def get(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def main():
    j=get('portals/common_operating_point_response')
    e=get('portals/electromagnetic_response')
    n=get('portals/near_degenerate_states')
    w=get('portals/weak_interaction_response')
    sc=get('mixed_matter/low_energy_scattering')
    dy=get('control/energy_transfer')
    rad=get('control/radiative_channels')
    pa=get('parameter_space/constraint_intersections')
    channel=next(g for g in j['mixed_structures'] if g['structure']=='II_two_scalar')
    assert channel['rows'][0]['numerical_rank']==2
    assert all(x['candidate_conditional_no_s_bound_Bargmann'] for x in sc['cases'])
    by_filter={k:{key:v[key] for key in ['count','count_ignoring_c_tag',
                                   'minimum_required_occupancy_if_one_site_per_H',
                                   'distinct_rows_with_required_occupancy_at_most_one']}
               for k,v in pa['counts'].items()}
    result={
        'stage':6,
        'evidence':'Separate matched or leading-order benchmarks; not one verified whole physical parameter set.',
        'portals':{
           'same_point_source_derivative':j['selected']['J_channel_source_per_knob'],
           'same_point_two_output_derivative':channel['rows'][0],
           'H_optical_shift_Hz_at1um':e['H_optical_shift_Hz'],
           'weak_GF_me_squared_slope_tree_fixed_v':w['ln_GF_me_squared_dln_per_eV'],
           'flat_Jordan_F_does_not_mean_no_fifth_force':True,
           'near_degenerate':[x for x in n['crossing']
                              if x['form_pairs']==max(y['form_pairs'] for y in n['crossing'])],
           'near_equal_energies_do_not_imply_zero_switching_input':True,
        },
        'energy_and_momentum':{
           'dimensionless_mobile_1D_retarded':dy['source_and_work'],
           'separate_quasistatic_3D_ordinary_recoil_eV':dy['physical_3D_release']['with_free_COM_exact_E_ordinary_eV'],
           'direct_decay_benchmark_scope':rad['radiation_scope'],
           'full_physical_efficiency_and_lifetime_not_certified':True,
        },
        'projected_neutral_scattering':[
           {'eta':x['source']['eta'],
            'a_m':x['combined']['scattering_length_m'],
            'sigma_zero_energy_m2':x['combined']['zero_energy_cross_section_m2'],
            'integrated_Bargmann_upper':x['Bargmann_upper_contributions']['total_bound'],
            'searched_poles':x['combined']['searched_poles'],
            'scope':'Single-channel frozen projection; does not certify absence in full five-body model.'}
            for x in sc['cases']],
        'feasibility':{
           'complete_physical_demonstrations':pa['certified_joint_domains'],
           'screened_grid_rows':get('parameter_space/feasibility_scan')['count'],
           'screen_intersections':by_filter,
           'all_conditions_blocked_by':pa['unresolved_requirements'],
           'next':'Find neutral retention/capture with a material-compatible portal and validate a physical point throughout.',
        },
        'results':{
           'report':'results/gauge_comparison/report_stage6.md',
           'common_response':'results/gauge_comparison/portals/common_operating_point_response.json',
           'motion':'results/gauge_comparison/control/coupled_dynamics.json',
           'neutral_scattering':'results/gauge_comparison/mixed_matter/low_energy_scattering.json',
           'feasibility':'results/gauge_comparison/parameter_space/constraint_intersections.json',
           'discovery':'results/gauge_comparison/observability/discovery_conditions.md',
        },
    }
    (ROOT/'summary_stage6.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
