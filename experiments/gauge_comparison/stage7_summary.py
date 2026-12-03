"""Summarize Stage VII measurements and incompatible evidence scopes."""
import json
from pathlib import Path

R=Path('results/gauge_comparison')

def get(path):
    return json.loads((R/(path+'.json')).read_text())

def write(path,data):
    (R/(path+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def main():
    a=get('parameter_space/stage6_candidate_audit')['rows']
    p=get('pure_mana/condensation_conditions')['cases']
    cap=get('mixed_matter/storage_capacity')['cases']
    b=get('mixed_matter/collective_trapping')['cases']
    d=get('observability/available_mana_mass')
    earth=get('astrophysics/gravitational_capture')['data']
    opt=get('observability/required_mana_mass')['data']
    a1=get('natural_formation/reaction_channels')
    assert len(a)==len(p)==6 and len(b)==5
    assert d['no_estimated_real_abundance']
    joint=[]
    key=lambda r:(r['m0_eV'],r['alpha0'],tuple(r['mphi_eV']),r['W_mana_scale'],r['W_ordinary_scale'])
    for r in a[1:]:
        pure=next(v for v in p if key(v['source_knobs']) == key(r))
        mixed=next(v for v in b if key(v['witness']) == key(r))
        capacity=next(v for v in cap if key(v['witness']) == key(r))
        assert mixed['witness']['kinetic_cross_c']==r['kinetic_cross_c']
        identifier=r['identifier']
        m=r['zero_background_1kg_required_mass_kg']
        requirement=[g for g in opt if g['identifier']==identifier and g['force_threshold_N']==1e-6]
        def choose(gg):
            return next(g['minimum_kg_at_fixed_geometry'] for g in requirement if g['gap_m']==gg)
        depth=mixed['field']['infinite_medium_depth_eV']
        assert not any(v['binary_identical_column_capture_probability'] for v in earth if
              v['identifier']==identifier and v['body']=='Earth_like' and v['v_infty_m_s']==220000.)
        joint.append({'identifier':identifier,'inputs_reused_without_retuning':{
                   k:r[k] for k in ['m0_eV','alpha0','mphi_eV','W_mana_scale','W_ordinary_scale','kinetic_cross_c']},
                      'fixed_1kg_sphere_required_kg_at_1cm':m,'fixed_1kg_sphere_required_kg_at_1mm':choose(.001),
                      'one_site_overfill_at_1cm':r['site_overfill_ratio'],
                      'dilute_tail_model_mass_density_ceiling_kg_m3':pure['tail_dilute_mass_density_ceiling_kg_m3'],
                      'pure_bulk_EOS_demonstrated':False,
                      'scalar_saturated_ordinary_material_depth_eV':depth,
                      'conditional_noninteracting_single_spin_fermion_mass_upper_to_required_ratio':
                          capacity['ratio_conditional_fermion_orbital_mass_upper_to_target'],
                      'actual_neutral_storage_and_capacity_demonstrated':False,
                      'Earth_220_km_s_single_collision_capture_in_surface_models':False,
                      'real_natural_supply_known':False,
                      'naturally_detectable_complete_chain':False})
    write('parameter_space/final_constraint_intersections',{'point_count':len(joint),'table':joint,
           'certified_complete_points':0,
           'anchor_excluded_from_bulk_proxies':'Stage VI strong common anchor has a nonperturbative ordinary background.',
           'certifies_global_nonexistence':False})
    write('summary_stage7',{'stage':7,'report':'results/gauge_comparison/report_stage7.md',
       'recombination_evidence_path':'results/gauge_comparison/natural_formation/reaction_channels.json',
       'formal_reaction_table_nonempty':bool(a1),
       'natural_routes':[
           {'route':'independent_pure_mana','classification':'unresolved',
            'established_substeps':['small charged dimer stability', 'computed binary radiative mechanism',
              'attractive neutral tails'], 'unresolved':['quantitative second step','many-body core and EOS','cooling and source']},
           {'route':'mixed_matter','classification':'limited_exclusion_and_unresolved',
            'established_substeps':['projected zero-temperature individual bound levels',
                                      'extremely weak room-temperature ideal enrichment'],
            'unresolved':['real mixed host storage capacity','nonelastic capture','other chemical structures']},
           {'route':'natural_astrophysical_environments','classification':'conditional_with_limited_exclusions',
            'established_substeps':['exact no static conservative capture for positive incident energy',
                                     'conditional finite-speed dissipative transport proxy and supply inversion'],
            'unresolved':['natural supply','coupled dense environment and surface localization','net radiative cooling']}],
       'max_strict_homogeneous_host_scalar_depth_eV':max(z['scalar_saturated_ordinary_material_depth_eV'] for z in joint),
       'minimum_fixed_1kg_1cm_required_mana_kg':min(z['fixed_1kg_sphere_required_kg_at_1cm'] for z in joint),
       'minimum_fixed_1kg_1mm_required_mana_kg':min(z['fixed_1kg_sphere_required_kg_at_1mm'] for z in joint),
       'certified_natural_sources':0,
       'adoption_recommendation':'Additional core verification; no final model choice. Separate benchmark utility from natural-material requirement.'})

if __name__=='__main__':
    main()
