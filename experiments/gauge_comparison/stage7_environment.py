"""Natural accumulation diagnostics using exactly the Stage VI archived cases."""
from pathlib import Path
from itertools import product
from math import exp, expm1, pi, sqrt
import json

import numpy as np
from scipy.integrate import quad

from .stage6_feasibility import (R, HBAR, HC, C, EV_KG, KB, QE, G, scan_row,
                                 state_inputs, ordinary_slopes, center_phi, shell_acc, geometry, write)

YEAR=31557600.
BODIES={
 'Earth_like': dict(M=5.9722e24, radius=6.371e6, temperature_K=300., age_year=4.5e9),
 'Sun_like': dict(M=1.9884e30, radius=6.957e8, temperature_K=5772., age_year=4.5e9),
}
REFERENCE='https://nssdc.gsfc.nasa.gov/planetary/factsheet/sunfact.html'


def archived():
    p=json.loads((R/'parameter_space/constraint_intersections.json').read_text())
    strict=p['counts']['also_ordinary_below_1pct_Newtonian']
    src=p['common_anchor']
    inputs=state_inputs()
    configs=[]
    for name,row in [('VI_anchor_not_bulk_valid',src)]+[(f'VI_strict_{i+1}',v)
                       for i,v in enumerate(strict['first_by_force_only'])]:
        row_recomputed=scan_row(row['m0_eV'],row['alpha0'],row['mphi_eV'][0],row['W_mana_scale'],
                              row['W_ordinary_scale'],row['kinetic_cross_c'],*inputs,record_detail=True)
        aa=['pure_mana_fixed_density_acc_m_s2','ordinary_fixed_density_acc_m_s2',
            'dissociation_floor_eV','min_mass_fraction_if_mana_added_to_independent_calibrated_background']
        errors={a:abs(row_recomputed[a]/row[a]-1) for a in aa}
        assert max(errors.values())<2e-12,(name,errors)
        dictrow=dict(row_recomputed,identifier=name,replay_relative_errors=errors,
               matching_order='Leading c^0 source and matched ordinary derivatives; vector c remains a tag, not included in scalar transport',
               EFT_cutoff_status='Undetermined; Wilson inverse scales are not measured cutoff',
               archived_source='results/gauge_comparison/parameter_space/constraint_intersections.json')
        mh= row_recomputed['hydrogen_mass_eV']
        dictrow['one_site_capacity_mass_fraction_approx']=dictrow['mana_rest_mass_eV']/mh
        dictrow['zero_background_1kg_required_mass_kg']=dictrow['min_mass_fraction_if_mana_added_to_independent_calibrated_background']
        dictrow['site_overfill_ratio']=dictrow['zero_background_1kg_required_mass_kg']/dictrow['one_site_capacity_mass_fraction_approx']
        configs.append(dictrow)
    assert len(configs)-1==strict['count_ignoring_c_tag']==5
    return configs


def beta_loss(m,M):
    return 4*m*M/(m+M)**2


def escape_surface(M,R):
    return sqrt(2*G*M/R)


def focus_area(u,ve,r):
    return pi*r*r*(1+(ve/u)**2)


def sigma_eV2(qcoeff,masses,mu,v,xmin=0.,xmax=2.,transfer=False):
    """Angle x=1-cos(theta); Yukawa V=-g/r exp(-mr), g includes 1/(4 pi)."""
    if xmin>=xmax:
        return 0.
    m2=np.asarray(masses)**2
    A=2*(mu*v)**2
    # Parameterize x logarithmically to resolve the forward peak.
    xscale=m2.min()/A if A else 1.
    a=np.log1p(xmin/xscale)
    b=np.log1p(xmax/xscale)
    if b<=a:
        return 0.
    def vv(z):
        x=xscale*np.expm1(z)
        return float(np.sum(qcoeff/(m2+A*x)))**2*xscale*np.exp(z)*(x if transfer else 1.)
    # Scale away the small charges so quadrature tolerance is relative.
    n=float(np.max(abs(qcoeff/m2)))
    if n==0:
        return 0.
    integ=quad(lambda z: vv(z)/n**2,a,b,epsabs=1e-13,epsrel=3e-11)[0]*n**2
    return 8*pi*mu**2*integ


def single_capture(row,b,u,target_multiple=1):
    """Independent stationary target calculation, not transport in dense matter."""
    r=b['radius']; mass=b['M']; ve=escape_surface(mass,r)
    w=sqrt(u*u+ve*ve)
    md=row['mana_rest_mass_eV']
    mo=row['hydrogen_mass_eV']*target_multiple
    qm=np.array(row['mana_ground_and_two_bright_charges'][0])
    qo=np.array(row['H_ground_charge'])*target_multiple
    sm=np.array(row['mphi_eV'])
    mu=md*mo/(md+mo)
    gs=qm*qo/(4*pi)
    beta=beta_loss(md,mo)
    xmin=2*(u/w)**2/beta
    # Range of the interaction is longer than microscopic matter spacing;
    # only independent nonzero hard recoil is represented by the binary gas.
    s=sigma_eV2(gs,sm,mu,w/C,xmin)*HC**2
    s_full=sigma_eV2(gs,sm,mu,w/C)*HC**2
    opp_column=mass/(pi*r*r)/(mo*EV_KG)
    tau=s*opp_column
    cap=-expm1(-tau)
    Hcol=focus_area(u,ve,r)*u
    binding=md*(ve/C)**2/2
    vb,vs = u/C, w/C
    recoil_min=2*(mu*vs)**2*xmin if xmin<2. else None
    return {'v_infty_m_s':u,'v_surface_m_s':w,'surface_escape_m_s':ve,
            'mass_ratio_mana_to_target':md/mo,'max_energy_loss_fraction':beta,
            'minimum_energy_loss_fraction':(u/w)**2,
            'u_max_for_single_surface_scatter_m_s':ve*sqrt(beta/(1-beta)) if beta<1 else None,
            'kinetic_energy_at_infty_eV':md*vb*vb/2,
            'kinematically_allowed_single_surface_scatter':bool(xmin<2),
            'q_min_to_capture_eV':sqrt(recoil_min) if recoil_min is not None else None,
            'binary_Born_parameter':float(np.sum(2*mu*abs(gs)/sm)),
            'total_scalar_elastic_cross_section_m2_diagnostic_not_stopping':s_full,
            'single_scatter_capture_cross_section_m2_scalar_only':s,
            'projected_target_column_m2':opp_column,
            'binary_identical_column_capture_probability':cap,
            'geometric_focused_interception_m3_s':Hcol,
            'conditional_capture_m3_s_per_ambient_number_density':Hcol*cap,
            'surface_binding_to_kBT': binding/(KB*b['temperature_K']),
            'temperature_K':b['temperature_K'],
            'isothermal_surface_scale_height_m':KB*b['temperature_K']*QE/
              ((md*EV_KG)*G*mass/r**2),
            'local_escape_Maxwell_tail_if_thermalized':maxwell_tail(binding/(KB*b['temperature_K']))}


def average_capture(row,b,speed_dispersion,u_floor):
    # Independent cold rest targets plus a specified incident Maxwell distribution.
    # Log-speed quadrature resolves both gravitational focusing and the grazing limit.
    probe=single_capture(row,b,1.,1)
    umax=probe['u_max_for_single_surface_scatter_m_s']
    if umax<=u_floor:
        return 0.
    def g(t):
        u=exp(t)
        p=np.sqrt(2/pi)*u*u/speed_dispersion**3*exp(-.5*(u/speed_dispersion)**2)
        return single_capture(row,b,u,1)['conditional_capture_m3_s_per_ambient_number_density']*p*u
    A,B=np.log([u_floor,umax])
    samples=np.linspace(A,B,19)
    norm=max(g(t) for t in samples)
    if not norm:
        return 0.
    return norm*quad(lambda t:g(t)/norm,A,B,epsabs=1e-10,epsrel=1e-6,limit=120)[0]


def maxwell_tail(lam):
    from math import erfc
    return min(1.,erfc(sqrt(lam))+2/sqrt(pi)*sqrt(lam)*exp(-lam))


def accumulation(Crate,gamma,t):
    if gamma==0:
        return Crate*t
    return Crate*(-expm1(-gamma*t))/gamma


def drag(row,T,n):
    md=row['mana_rest_mass_eV']
    mo=row['hydrogen_mass_eV']
    mu=md*mo/(md+mo)
    masses=np.array(row['mphi_eV'])
    charges=np.array(row['mana_ground_and_two_bright_charges'][0])*np.array(row['H_ground_charge'])/(4*pi)
    # Maxwellian neutral gas thermal speed dispersion and Maxwell weighting
    # for a small center-of-mass relative velocity. Assume same kinetic T.
    s=C*sqrt(KB*T/mu)
    def integ(y):
        v=y*s
        st=sigma_eV2(charges,masses,mu,v/C,transfer=True)*HC**2
        return np.sqrt(2/pi)*y**5*exp(-y*y/2)*st
    scale=integ(1.)
    coefficient=(mu/md)*s*scale*quad(lambda y:integ(y)/scale,1e-5,12.,
                   epsabs=1e-10,epsrel=1e-7)[0]/3 if scale else 0.
    ell=HC/min(masses)
    occupancy=n*(4*pi/3)*ell**3
    dt=1/(n*coefficient) if coefficient else None
    return {'temperature_K':T,'ordinary_gas_density_m3':n,'linear_drag_coefficient_m3_s':coefficient,
            'conditional_stopping_time_s':dt,'comparison_time_s_1Myr':1e6*YEAR,
            'targets_per_force_range_sphere':occupancy,
            'dilute_range_screen_lt_point1':bool(occupancy<.1)}


def cooling(row,T,escape_fraction):
    # 3 m-sublevels per L=1 level; only old E1 branches, no pumping assumption.
    D=np.asarray(row['absolute_gap_eV'])
    gamma=1/np.asarray(row['partial_E1_lifetimes_s'])
    boltz=3*np.exp(-D/(KB*T))
    p=boltz/(1.+sum(boltz))
    L=float(np.sum(D*gamma*p))
    escaping=L*escape_fraction
    return {'temperature_K':T,'boltzmann_projected_excited_populations':p.tolist(),
            'computed_partial_E1_LTE_emissivity_eV_s_per_trimer':L,
            'assumed_escape_fraction':escape_fraction,
            'cooling_time_s_if_LTE_if_Q_from_thermal_bath':1.5*KB*T/escaping if escaping>1e-290 else None,
            'dissociation_floor_over_kBT':row['dissociation_floor_eV']/(KB*T),
            'intact_trimer_uncontrolled_if_floor_not_large':row['dissociation_floor_eV']<10*KB*T,
            'thermal_excitation_not_proven':True}


def main():
    configs=archived()
    write(R/'parameter_space','stage6_candidate_audit.json',{'rows':configs,
          'source_control':'6-stage anchor invalid as bulk; all and only the 5 distinct strict cases loaded, not re-fit',
          'ordinary_slopes_reference':'Stage VI same low-energy reference masses and matched sigma terms'})
    catalog=[]
    uptake=[]
    availability=[]
    req_rows=[]
    cooling_rows=[]
    thermal_rate_rows=[]
    bulk_tests=[]
    drag_rows=[]
    B=R/'astrophysics'
    O=R/'observability'
    for row in configs:
        ID=row['identifier']
        req=row['zero_background_1kg_required_mass_kg']
        QM=np.asarray(row['mana_ground_and_two_bright_charges'][0])
        QH=np.asarray(row['H_ground_charge'])
        sm=np.asarray(row['mphi_eV'])
        Md=row['mana_rest_mass_eV']
        r,_=geometry(1.,1000.,.01)
        test_g=1e-3
        for gap,threshold in product([.001,.01,.1],[1e-9,1e-6,1e-4]):
            acc=shell_acc(sm,1.,r,r+gap,QM/Md,QH/row['hydrogen_mass_eV'])
            reqg=threshold/(test_g*abs(acc)) if acc else None
            req_rows.append(dict(identifier=ID,force_threshold_N=threshold,gap_m=gap,
                    radius_m=r,minimum_kg_at_fixed_geometry=reqg,
                    possible_even_if_full_sphere_is_mana=(reqg is not None and reqg<=1),
                    ordinary_background_is_subtracted=True,
                    physically_predictive=False if 'not_bulk_valid' in ID else 'conditional'))
        for bname,b in BODIES.items():
            rho=3*b['M']/(4*pi*b['radius']**3)
            qi=QH/row['hydrogen_mass_eV']
            pc=center_phi(sm,rho,b['radius'],qi)
            # Large uniform sphere saturated center. The shift of one dilute probe is
            # not a solved Earth/EFT profile if the background validity is absent.
            dE=float(QM@pc)
            bulk_tests.append(dict(identifier=ID,body=bname,
                uniform_mean_density_kg_m3=rho,
                scalar_well_center_eV=dE, scalar_depth_over_kBT=abs(dE)/(KB*b['temperature_K']),
                ordinary_local_mass_log_shift=float(qi@pc),
                hydrostatic_or_real_material_eos=False))
            for sig,low in product([1e3,1e4,1e5],[.01,30.]):
                thermal_rate_rows.append(dict(identifier=ID,body=bname,
                     free_speed_Maxwell_dispersion_m_s=sig,lower_speed_cut_m_s=low,
                     retained_incident_Fraction=maxwell_tail(.5*(low/sig)**2),
                     gas_model_capture_m3_s_per_ambient_number_density=average_capture(row,b,sig,low)))
            for u,target in product([30.,100.,300.,1000.,10000.,30000.,220000.],[1,56]):
                data=single_capture(row,b,u,target)
                data.update(identifier=ID,body=bname,target_H_mass_and_charge_multiple=target)
                catalog.append(data)
                if target!=1:
                    continue
                hi=data['geometric_focused_interception_m3_s']*Md*EV_KG
                cap=data['conditional_capture_m3_s_per_ambient_number_density']*Md*EV_KG
                t=b['age_year']*YEAR
                for loss in [0.,1/t,1/(1e6*YEAR),1/(1e3*YEAR)]:
                    for delivery in [1.,1e-6,1e-12]:
                        # 'delivery' is the fraction of already captured material
                        # in the 1 kg sample; equality 1 is deliberately optimistic.
                        val=accumulation(cap*delivery,loss,t)
                        availability.append(dict(identifier=ID,body=bname,
                          v_infty_m_s=u,loss_rate_per_s=loss,
                          assumed_delivery_fraction=delivery,
                          available_sample_kg_per_free_m3=val,
                          min_ambient_number_per_m3_for_detectable_sample=req/val if val>1e-295 else None,
                          stage6_required_sample_kg=req))
                uptime=accumulation(hi,0.,t)
                uptake.append(dict(identifier=ID,body=bname,v_infty_m_s=u,
                    all_intercepted_kg_per_ambient_number_m3_max_no_loss=uptime,
                    single_scatter_kg_per_ambient_number_m3_no_loss=accumulation(cap,0.,t),
                    incoming_density_m3_min_for_required_sample_if_all_intercepted_and_delivered=req/uptime,
                    ambient_mass_density_kg_m3_for_whole_body_mean_4pct_if_all_retained=(
                        .04*b['M']/uptime)*Md*EV_KG,
                    coformation='No determined disk co-transport or cooling/radial distribution; these are transit-supply ceilings on the static-body route only.'))
        for T,n in product([30.,300.,3000.],[1e3,1e5,1e6,1e9,1e14]):
            drag_rows.append(dict(drag(row,T,n),identifier=ID))
        for T,f in product([300.,1000.,10000.,100000.,1000000.],[1.,.1,.001]):
            cooling_rows.append(dict(cooling(row,T,f),identifier=ID,
                 collisional_coefficient_m3_s_needed_for_LTE_at_trimer_density_1e20=(
                     1/np.asarray(row['partial_E1_lifetimes_s'])/1e20).tolist()))
    write(B,'gravitational_capture.json',{'celestial_constants_source':REFERENCE,'bodies':BODIES,'data':catalog,'conditional_speed_averages':thermal_rate_rows,
      'gravity_only_static_exact_capture_probability_for_positive_v_infty':0,
      'limits':['Cold isolated stationary targets, uniform projected column, surface w only. Not actual Earth/solar structure.',
                'Independent point-target Born calculations omit coherent material response, form factors, vector transport and multiscatter.',
                'H and 56-H-mass equal-nuclear-scalar-charge proxy are idealizations with no guaranteed material realization.',
                'Forward elastic total is not the capture rate. No conversion of stage VI zero-energy cross sections to these energies.']})
    write(B,'planetary_accumulation.json',{'transit_supply_bounds':uptake,'bulk_scalar_tests':bulk_tests,'conditional_dilute_drag':drag_rows,
      'limits':'gravity/scalar benchmark only; no solved protoplanetary drag, angular-momentum loss, segregation, cloud chemistry or surface transport'})
    write(B,'radiative_cooling.json',{'computed':'Computed E1 populations and escaping power in conditional LTE, with independently varied escape fraction.',
      'data':cooling_rows,'not_computed':['actual collisional excitation', 'optical depth', 'continuum/bremsstrahlung', 'real cosmic cooling history']})
    write(B,'initial_abundance_requirements.json',{'data':uptake,
         'interpretation':'Inverse conditional ambient supply only; initial cosmological abundance and spectrum are unknown.'})
    write(O,'required_mana_mass.json',{'data':req_rows,'capacity_model':'fixed density and fixed size; no special material assumed existent; ordinary subtraction assumed'})
    write(O,'available_mana_mass.json',{'rows':availability,
       'formula':'M_sample=f_delivery m C_per_density(n_infty) (1-exp(-Gamma t))/Gamma',
       'unknown':['source density','delivery fraction','retention or loss rate','other capture channels'],
       'no_estimated_real_abundance':True})
    strict=configs[1:]
    write(R/'parameter_space','accumulation_feasibility.json',{'families':[
       {'case':x['identifier'],'required_kg':x['zero_background_1kg_required_mass_kg'],
        'required_over_Witness_one_site_cap':x['site_overfill_ratio'],
        'ordinary_test_over_Newtonian':x['ordinary_fixed_density_acc_m_s2']/x['ordinary_1kg_test_newtonian_m_s2'],
        'leading_static_supported':True,'formation_to_natural_detection_verified':False} for x in strict]})
    make_plot(configs,catalog,req_rows)


def make_plot(configs,cat,req):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=R/'figures/stage7'; out.mkdir(parents=True,exist_ok=True)
    fig,axs=plt.subplots(1,3,figsize=(12.,3.6),layout='constrained')
    xs=np.arange(1,len(configs))
    axs[0].bar(xs,[x['site_overfill_ratio'] for x in configs[1:]])
    axs[0].axhline(1.,ls='--',c='k');axs[0].set(yscale='log',xlabel='Stage VI witness',ylabel='Required per one-site capacity')
    for name in BODIES:
        rows=[r for r in cat if r['identifier']=='VI_strict_1' and r['body']==name and r['target_H_mass_and_charge_multiple']==1]
        axs[1].semilogx([v['v_infty_m_s']/1e3 for v in rows],
              [v['minimum_energy_loss_fraction']/v['max_energy_loss_fraction'] for v in rows],'o-',label=name)
    axs[1].axhline(1.,ls='--',c='k');axs[1].set(yscale='log',xlabel='Incident speed (km/s)',ylabel='Required / maximal single loss')
    axs[1].legend(fontsize=8)
    for x in configs[1:]:
        rr=[v for v in req if v['identifier']==x['identifier'] and v['force_threshold_N']==1e-6]
        axs[2].loglog([v['gap_m'] for v in rr],[v['minimum_kg_at_fixed_geometry'] for v in rr],'o-',label=x['identifier'])
    axs[2].axhline(1.,ls='--',c='k');axs[2].set(xlabel='Gap (m)',ylabel='Required mana (kg)',title='1 micro-newton detection proxy')
    fig.savefig(out/'environment_witnesses.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    main()
