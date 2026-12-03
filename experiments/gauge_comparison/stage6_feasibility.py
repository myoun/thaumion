"""Stage VI E/F: shared-unit scaling and conditional macroscopic scalar test.

All EFT input choices are illustrative. No neutral bound-state or abundance prior.
"""
from itertools import product
import json
from pathlib import Path

import numpy as np

R = Path('results/gauge_comparison')
P = R/'parameter_space'
O = R/'observability'
F = R/'figures/stage6'
ME = 510998.95
MP = 938272088.16
ALPHA = 1/137.035999177
HBAR = 6.582119569e-16  # eV s
C = 299792458.
HC = HBAR*C  # eV m
QE = 1.602176634e-19  # J/eV
EV_KG = QE/C**2
KB = 8.617333262e-5  # eV/K
G = 6.67430e-11
W = 1e-12  # eV^-1, base Wilson slope (not the EFT cutoff)
EM = W*np.array([1., .2])
QCD = W*np.array([.15, 1.])
TE = 300.
QCD_IR = 3e8  # eV reference for dimensional matching diagnostic only


def write(root, file, val):
    root.mkdir(exist_ok=True, parents=True)
    (root/file).write_text(json.dumps(val,indent=2,allow_nan=False)+'\n')


def old(name):
    return json.loads((R/(name+'.json')).read_text())


def state_inputs():
    v = old('emergent_properties/stage5_state_sources')
    rad = old('emergent_properties/radiative_lifetimes')
    drive = old('emergent_properties/selective_control')
    match = lambda t: t['candidate']=='II_rank2_eta_1' and t.get('delta',0)==0
    s = next(t for t in v['cases'] if match(t) and t['mass_by_species']==[1.,1.,1.])
    rr = next(t for t in rad['cases'] if match(t))
    d = next(t for t in drive['cases'] if match(t))['time_scan'][0]
    return (np.array([t['source_vector'] for t in s['states'][:3]]),
            np.array(s['energies'][:3]), s['threshold'],
            np.array([t['E1_sum_over_m0_alpha0_5'] for t in rr['E1_rows']]), d)


def ordinary_slopes():
    # LO nucleon matching: fixed quark/electron masses; sigma_piN and sigma_s
    # from arXiv:2412.01535. Illustrative proton EM self-energy from the
    # Damour-Donoghue arXiv:1007.2792 single-nucleon electromagnetic term.
    mu = ME*MP/(ME+MP)
    bind = .5*mu*ALPHA**2
    m_h = ME+MP-bind
    demp = .63e6
    # Strong n-p splitting after removing the modeled EM term.
    strong_split = 1.293332e6 - (-.13e6 - demp)
    sigma_p = 41.9e6 + 30e6 - .5*strong_split
    mp_derivative = (MP-sigma_p)*QCD + demp*EM
    h_derivative = mp_derivative-bind*(2*EM+ME/(ME+MP)*mp_derivative/MP)
    return m_h, h_derivative/m_h


def units(m0, a):
    return m0*a*a, HC/(m0*a), HBAR/(m0*a*a)


def geometry(mass_kg, rho, gap_m):
    r = float(np.cbrt(3*mass_kg/(4*np.pi*rho)))
    return r, r+gap_m


def u_center(x):
    # 1-(1+x)*exp(-x) avoids subtracting near-unity quantities.
    return np.where(x<1e-3, x*x*(.5-x/3+x*x/8-x**3/30),
                    -np.expm1(-x)-x*np.exp(-x))


def outside_factor(x, y):
    """(3*(x*cosh(x)-sinh(x))/x^3)*exp(-y); r >= radius."""
    x, y = np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(y,dtype=float))
    if (x<=0).any() or (y<x).any():
        raise ValueError('positive mass/radius, outside only')
    out = np.empty_like(x)
    z = x < .025
    out[z] = np.exp(-y[z])*(1+x[z]**2/10+x[z]**4/280+x[z]**6/15120)
    zz = x[~z]
    out[~z] = (1.5/zz**2)*np.exp(-(y[~z]-zz))*(
        1-1/zz+(1+1/zz)*np.exp(-2*zz))
    return out


def center_phi(masses, rho, radius, dlnm):
    # Uniform source q*n = rho_energy_density * d ln m/d phi.
    rho_ev4 = rho/EV_KG*HC**3
    return -rho_ev4*dlnm*u_center(masses*radius/HC)/masses**2


def shell_acc(masses, source_mass, radius, r, dsrc, dtest):
    """Point-test acceleration towards center; both sources may have signed q."""
    y=masses*r/HC
    # ∂_r(r^-1 exp(-mr)) gives (1+mr) exp(-mr)/r², in natural units.
    return float(C*C*HC/r**2*(source_mass/EV_KG)/(4*np.pi)*
                 np.sum(dsrc*dtest*(1+y)*outside_factor(masses*radius/HC,y)))


def tail_screen(phi_m, qm, mh, qh, relmass):
    # Bargmann sufficient test for absence of s bound states IN PURE, attractive,
    # point-Yukawa model, integrated over the full half-axis. No vector/core here.
    if not ((qm*qh)>=0).all():
        return None
    return float(relmass*np.sum(qm*qh/(2*np.pi*phi_m)))


def scan_row(m0, alpha0, m1, w_m, w_o, mixing, S, eig, th, coef, pulse,
             record_detail=False):
    e0, a0, t0 = units(m0,alpha0)
    masses = m1*np.array([1.,3.])
    mh, dh = ordinary_slopes()
    dh = dh*w_o
    mana_rest = 3*m0+e0*eig[0]
    qm = e0*S*w_m*W
    dm = qm[0]/mana_rest
    dsigma = QCD*w_o
    dalpha = EM*w_o
    rates = coef*m0/HBAR*alpha0**5
    r, at = geometry(1.,1000.,.01)
    phiO = center_phi(masses,1000.,r,dh)
    acc = shell_acc(masses,1.,r,at,dm,dh)
    ordinary = shell_acc(masses,1.,r,at,dh,dh)
    traj = shell_acc(masses,1.,r,at,(qm[2]-qm[0])/mana_rest,dh)
    grav = G/at**2
    # Uniform 1 kg source, 1 g point test, F>=1 μN illustrative (a>=1e-3).
    areq = 1e-3
    f = areq/abs(acc) if acc else None
    # Allowed changes are engineering screens, not empirical exclusion bounds.
    # The energy per atom is Q_H*phi; its factor 1/2 for total energy
    # does not enter this local scale comparison.
    local_e = abs(float(mh*(dh@phiO)))
    local_alpha = abs(float(dalpha@phiO))
    local_qcd = abs(float(dsigma@phiO))
    pure_phi = center_phi(masses,1000.,r,dm)
    internal_floor = th-eig[0]
    survival = np.exp(-rates*pulse['total_duration']*t0)
    natural_M2 = QCD_IR**4*np.outer(dsigma,dsigma)
    nat = float(np.linalg.eigvalsh(natural_M2/np.outer(masses,masses))[-1])
    # One photon exchange in a massive charged vacuum loop (two loops).
    # This is power counting for spin-1/2 constituents, not a computed
    # threshold: omit unknown order-one coefficients, signs and UV terms.
    mana_M2_diag = ((4*np.pi*alpha0)/(16*np.pi**2)**2)*m0**4*(w_m*W)**2*np.array([6.,8.])
    mana_nat = float(max(mana_M2_diag/masses**2))
    # A scale estimate using QCD vacuum contribution, not computed threshold or
    # explicit fine tuning. Scalar derivative renormalization left open.
    s_scale = float(e0/max(np.linalg.norm(qm[0]),np.finfo(float).tiny))
    perturb = float(np.max(abs(w_m*W*(phiO+pure_phi))))
    chemistry = local_e<.01 and local_alpha<1e-3 and local_qcd<1e-3
    flags = {
        'NR_velocity_proxy_lt_point1': 3*alpha0<.1,
        'dissociation_floor_gt_10kT_300K': bool(internal_floor*e0>10*KB*TE),
        'partial_E1_survival_99pct_during_pulse': bool(min(survival)>.99),
        'ordinary_bulk_scalar_energy_lt_0p01eV_per_atom': bool(chemistry),
        'mana_local_Wilson_argument_lt_point01': bool(perturb<.01),
        # Engineering screen on familiar ordinary-versus-ordinary motion,
        # deliberately not a terrestrial experimental bound.
        'ordinary_1kg_test_anomalous_acc_lt_point01_m_s2': abs(ordinary)<.01,
        'ordinary_1kg_test_anomalous_acc_lt_1pct_Newtonian': abs(ordinary)<.01*grav,
        'ground_state_detectable_if_pure_1kg_source': abs(acc)>areq,
        'QCD_threshold_proxy_no_enhancement_over_input_mass_squared': nat<=1.,
        'mana_threshold_proxy_no_enhancement_over_input_mass_squared': mana_nat<=1.,
    }
    esc = {
        'm0_eV':m0,'alpha0':alpha0,'mphi_eV':masses.tolist(),
        'W_mana_scale':w_m,'W_ordinary_scale':w_o,'kinetic_cross_c':mixing,
        'dissociation_floor_eV':float(internal_floor*e0),
        'pulse_s':t0*pulse['total_duration'], 'partial_E1_lifetimes_s':(1/rates).tolist(),
        'ordinary_center_scalar_eV_per_atom':local_e,
        'pure_mana_fixed_density_acc_m_s2':acc,
        'ordinary_fixed_density_acc_m_s2':ordinary,
        'ordinary_1kg_test_newtonian_m_s2':grav,
        'local_mana_Wilson_argument':perturb,
        'excited_minus_ground_acc_m_s2':traj,
        'min_mass_fraction_if_mana_added_to_independent_calibrated_background':f,
        'dimensionless_QCD_threshold_rank1_mass_matrix_estimate':nat,
        'dimensionless_mana_threshold_2loop_diag_estimate':mana_nat,
        'classification_flags':flags,
        'caveat': 'leading c^0 scalar charges; nonzero c only enters labeled 3-gauge positive K check',
        'gauge_K_min_eig':float(1-abs(mixing)/np.sqrt(alpha0/ALPHA+mixing**2)),
    }
    if record_detail:
        qh=mh*dh
        b_bound=tail_screen(masses,qm[0],mh,qh,mh*mana_rest/(mh+mana_rest))
        e_gap=(eig[1:]-eig[0])*e0
        k_m=1/(mana_rest*EV_KG)
        # Classical canonical massless traveling-wave fluence, under those
        # irradiation assumptions only. Not device input or coupling efficiency.
        electric_nat_per_unit = e0*(HC/a0)/np.sqrt(4*np.pi*alpha0)
        energy_density_SI = electric_nat_per_unit**2 * QE/HC**3
        esc.update({
           'e0_eV':e0,'a0_m':a0,'t0_s':t0,'range_m':(HC/masses).tolist(),
           'hydrogen_mass_eV':mh,'mana_rest_mass_eV':mana_rest,
           'H_ground_charge':qh.tolist(),'mana_ground_and_two_bright_charges':qm.tolist(),
           'hydrogen_dlnM_dphi_eV_inv':dh.tolist(),
           'ordinary_center_phi_eV':phiO.tolist(),'pure_mana_center_phi_eV':pure_phi.tolist(),
           'ordinary_center_abs_dln_alpha':local_alpha,'ordinary_center_abs_dln_Lambda':local_qcd,
           'source_radius_m':r,'point_test_distance_from_center_m':at,'force_detection_N':areq*.001,
           'newtonian_point_acc_m_s2':grav,'pure_mana_scalar_to_Newtonian':acc/grav,
           'ordinary_scalar_to_Newtonian':ordinary/grav,'S_reference_scale_eV':s_scale,
           'scalar_only_point_yukawa_Bargmann_upper_for_s_count':b_bound,
           'absolute_gap_eV':e_gap.tolist(),'angular_carrier_omega_s_inv':(e_gap/HBAR).tolist(),
           'carrier_frequency_Hz':(e_gap/(2*np.pi*HBAR)).tolist(),
           'one_photon_vacuum_wavelength_m':(2*np.pi*HC/e_gap).tolist(),
           'photon_per_single_trimer_excitation_required_eV':e_gap.tolist(),
           'lossless_1kg_mana_excitation_J':(e_gap*QE*k_m).tolist(),
           'E1_pump_lower_W_per_kg_if_fully_excited':(rates*e_gap*QE*k_m).tolist(),
           'E1_survival_over_projected_drive':survival.tolist(),
           'projected_pulse_input_work_eV_per_trimer':float(e0*pulse['mean_work']),
           'counterfactual_plane_wave_fluence_J_per_m2_pulse':float(
                    sum(pulse['fluences'])*t0*C*energy_density_SI),
           'bare_vector_EM_and_K_matched': 'Stage V rational norm: electron-proton strength fixed; induced +c^2 q_a q_b in mana Gram',
           'charge_order':['g','e0','e1'],
        })
    return esc


def make_plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    F.mkdir(exist_ok=True,parents=True)
    m0 = ME
    subset = [r for r in rows if r['m0_eV']==m0 and r['alpha0']==ALPHA and r['kinetic_cross_c']==.01]
    fig, ax = plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for wo in [1.,1e-9,1e-13,1e-15]:
        a = sorted((r for r in subset if r['W_mana_scale']==1 and r['W_ordinary_scale']==wo),key=lambda r:r['mphi_eV'][0])
        ax[0].loglog([r['mphi_eV'][0] for r in a],
                     [max(abs(r['pure_mana_fixed_density_acc_m_s2']),1e-80) for r in a],'o-',label=f'Ordinary slope x {wo:g}')
    ax[0].axhline(.001,ls='--',c='gray',label='Assumed force threshold')
    ax[0].set(xlabel='Light scalar mass (eV)',ylabel='1 kg pure source acceleration (m/s^2)',
              title='Fixed geometry; not source formation',ylim=(1e-22,1e23))
    ax[0].legend(fontsize=7)
    ax[1].scatter([max(r['ordinary_center_scalar_eV_per_atom'],1e-30) for r in subset],
                  [max(abs(r['pure_mana_fixed_density_acc_m_s2']),1e-29) for r in subset],
                  c=[np.log10(r['W_mana_scale']) for r in subset],s=12,alpha=.5,cmap='viridis')
    ax[1].set(xscale='log',yscale='log',xlabel='Ordinary self shift (eV per atom)',
              ylabel='Hypothetical source acceleration (m/s^2)',title='Signal versus ordinary self-interaction',
              ylim=(1e-29,1e23))
    ax[1].axvline(.01,ls='--',c='gray')
    ax[1].axhline(.001,ls='--',c='gray')
    fig.savefig(F/'stage6_feasibility.png',dpi=180)
    plt.close(fig)


def main():
    S,eig,th,coef,pulse = state_inputs()
    common=scan_row(ME,ALPHA,1e-6,1.,1.,.01,S,eig,th,coef,pulse,True)
    scale_axes=[[ME/100,ME,ME*100],[.0003,.001,.003,ALPHA,.015,.03],
                [1e-9, 1e-8,1e-7,1e-6,3e-6,1e-5,1e-4,1e-3],
                [1e-6,1e-4,.01,1.,100.],[1e-15,1e-13,1e-11,1e-10,1e-9,1e-8,1e-6,1e-3,.01,1.],[0.,.01]]
    screening=['NR_velocity_proxy_lt_point1','dissociation_floor_gt_10kT_300K',
               'partial_E1_survival_99pct_during_pulse','ordinary_bulk_scalar_energy_lt_0p01eV_per_atom',
               'mana_local_Wilson_argument_lt_point01',
               'ordinary_1kg_test_anomalous_acc_lt_point01_m_s2']
    rows = [scan_row(*p,S,eig,th,coef,pulse) for p in product(*scale_axes)]
    def filtered(flags):
        return [r for r in rows if all(r['classification_flags'][f] for f in flags)]
    checkpoint={}
    for name, keys in [('microscopic_and_material_proxies',screening),
                        ('also_visible_if_assumed_pure_source',screening+['ground_state_detectable_if_pure_1kg_source']),
                        ('also_QCD_threshold_proxy',screening+['ground_state_detectable_if_pure_1kg_source',
                        'QCD_threshold_proxy_no_enhancement_over_input_mass_squared']),
                        ('also_both_threshold_proxies',screening+['ground_state_detectable_if_pure_1kg_source',
                        'QCD_threshold_proxy_no_enhancement_over_input_mass_squared',
                        'mana_threshold_proxy_no_enhancement_over_input_mass_squared']),
                        ('also_ordinary_below_1pct_Newtonian',screening+['ground_state_detectable_if_pure_1kg_source',
                        'QCD_threshold_proxy_no_enhancement_over_input_mass_squared',
                        'mana_threshold_proxy_no_enhancement_over_input_mass_squared',
                        'ordinary_1kg_test_anomalous_acc_lt_1pct_Newtonian'])]:
        matches=filtered(keys)
        picks=sorted(matches,key=lambda r:r['min_mass_fraction_if_mana_added_to_independent_calibrated_background'] or 1e100)
        phys = list({(x['m0_eV'],x['alpha0'],x['mphi_eV'][0],
                      x['W_mana_scale'],x['W_ordinary_scale']):x for x in picks}.values())
        mh, _ = ordinary_slopes()
        site_f = [mh*x['min_mass_fraction_if_mana_added_to_independent_calibrated_background']/
                   (x['m0_eV']*(3+x['alpha0']**2*eig[0])) for x in phys
                   if x['min_mass_fraction_if_mana_added_to_independent_calibrated_background'] is not None]
        checkpoint[name]={'flags':keys,'count':len(matches),
                          'count_ignoring_c_tag':len(phys),'first_by_force_only':phys[:5],
                          'minimum_required_occupancy_if_one_site_per_H': min(site_f, default=None),
                          'distinct_rows_with_required_occupancy_at_most_one': int(sum(o<=1.0 for o in site_f))}
    common_keys=['m0_eV','alpha0','e0_eV','a0_m','t0_s','hydrogen_mass_eV','mana_rest_mass_eV','mphi_eV',
        'range_m','absolute_gap_eV','angular_carrier_omega_s_inv','carrier_frequency_Hz','one_photon_vacuum_wavelength_m',
        'partial_E1_lifetimes_s','pulse_s','dissociation_floor_eV']
    write(P,'common_units.json',{'convention':'hbar=c=1 before conversion; m input is rest energy',
        'constants': {'hbar_eV_s':HBAR,'hbar_c_eV_m':HC,'eV_energy_J':QE,'1eV_rest_mass_kg':EV_KG},
        'anchors':{k:common[k] for k in common_keys},'recoil_applies':'Vacuum line wavelengths are unrecoiled Ritz estimates; E1 values partial.',
        'rescalings':["E0=m0 alpha0^2", "a0=hbar c/(m0 alpha0)",
        "t0=hbar/E0", "range=hbar c/mphi", "Gamma=C1 m0 alpha0^5/hbar"]})
    write(P,'parameter_definitions.json',{'candidate':'II eta=1, equal masses',
        'matching':'IR calibrated ordinary alpha, fixed electron and quark masses. Dimensional E/F sweep uses leading c^0 spectrum and sources; c nonzero is a vector-consistency tag, not a recalculated microscopic spectral solution.',
        'anchor':{k:common[k] for k in list(common)[:6]},'phi_kinetic':'canonical, diagonal; m2/m1=3',
        'log_slope_ordinary_dlnAlpha_base_eV_inv':EM.tolist(),'log_slope_ordinary_dlnLambda_base_eV_inv':QCD.tolist(),
        'log_slope_mana_dlnZ_base_eV_inv':(W*np.eye(2)).tolist(),
        'matching_sources':['https://arxiv.org/abs/1007.2792','https://arxiv.org/abs/2412.01535'],
        'mass_scalar_matching':'tree, fixed renormalized matter masses as specified; UV matching, vacuum counterterms, natural abundance, material response and real external drive remain open.',
        'axes_names':['m0_eV','alpha0','m1_eV','Wilson_mana_multiplier','Wilson_ordinary_multiplier','kinetic_cross_c'],
        'axes_values':scale_axes})
    write(P,'feasibility_scan.json',{'purpose':'Deterministic conditional grid, not posterior or exhaustive search.',
        'macroscreen':'1 kg 1000 kg/m3 homogeneous trial sphere, point test 1 cm from surface. Ordinary sphere is hydrogen-like nucleons by mass, not lab hydrogen at that density. Linear Yukawa output not reliable in large-shift rows.', 'count':len(rows),'rows':rows})
    write(P,'constraint_intersections.json',{'common_anchor':common,'counts':checkpoint,
        'certified_joint_domains':0,
        'unresolved_requirements':['neutral binding and capture', 'availability of a stable or retained macroscopic source', 'ordinary bulk chemistry under new forces', 'UV matching and radiative stability','actual illumination, continuum and full lifetime', 'observability in natural conditions']})
    write(P,'tradeoff_analysis.json',{'absolute_mana_coupling':'fixed mass: gap ~ alpha^2, size ~ alpha^-1, E1 lifetime ~ alpha^-5, drive time at constant dimensionless protocol ~ alpha^-2, gamma*t_drive ~ alpha^3',
        'macro':'ground-state force ~ W_m W_o; ordinary self interaction ~ W_o^2; ordinary QCD vacuum curvature estimate ~ W_o^2. For larger than the range, sources add only over a skin depth.',
        'range_naturalness':'QCD low-energy heuristic mass-squared response of order Lambda_QCD^4*(dlnLambda outer dlnLambda); unknown sign, coefficient, counterterms and other operators. No regulator-dependent power divergence asserted as measured mass.',
        'mana_threshold_proxy':'Generic massive charged Dirac matter two-loop vacuum power counting: alpha times m0^4 times (dlnZ)^2 with explicit 4pi/(16pi^2)^2 and channel sums q^2=[6,8]. No computed matching, protection or lower bound.',
        'physics_absence_test':'No observed fully supported point; the search and the radiative estimate cannot exclude all parameter space.'})
    masses=np.array(common['mphi_eV'])
    mh,dh=ordinary_slopes()
    macro=[]
    for M,gap,f_m in product([1e-6,1e-3,1.],[.001,.01,.1,1.],[1e-6,.001,1.]):
        r,rr=geometry(M,1000.,gap)
        md=np.array(common['mana_ground_and_two_bright_charges'])/common['mana_rest_mass_eV']
        acc=shell_acc(masses,M*f_m,r,rr,md[0],dh)
        ext=shell_acc(masses,M*f_m,r,rr,md[2]-md[0],dh)
        macro.append(dict(source_mass_kg=M,mass_fraction=f_m,radius_m=r,gap_m=gap,
            acceleration_m_s2=acc,excited_minus_ground_m_s2=ext,
            force_1g_test_N=acc*.001))
    write(O,'macroscopic_sources.json',{'geometry':'uniform imposed density 1000 kg/m3; only mana contribution at fixed background; scalar self-shifts at baseline invalidate extrapolation to ordinary source. No natural or stable source is implied.',
        'conditional_observability_forces_N':[1e-9,1e-6,1e-4],'data':macro,
        'ground_source':'static conservative force, not cyclic energy production',
        'excited_source':'must pay pump and loss energy; E1 partial pump lower bound pertains to a hypothetical fully excited 1 kg source'})
    abundance=[]
    top_rows=[(category,q) for category in ['also_both_threshold_proxies',
          'also_ordinary_below_1pct_Newtonian'] for q in checkpoint[category]['first_by_force_only']]
    for category,q in top_rows:
        details=scan_row(q['m0_eV'],q['alpha0'],q['mphi_eV'][0],
                         q['W_mana_scale'],q['W_ordinary_scale'],q['kinetic_cross_c'],
                         S,eig,th,coef,pulse,record_detail=True)
        f=q['min_mass_fraction_if_mana_added_to_independent_calibrated_background']
        m_trimer=(3*q['m0_eV']+q['m0_eV']*q['alpha0']**2*eig[0])*EV_KG
        n_req=1000*f/m_trimer
        n_sites=1000/(mh*EV_KG)
        for loss, free in product([1e-9,1e-3,1.],[1.,1e6,1e12]):
            abundance.append(dict(screen=category,row=q,scalar_only_point_yukawa_bargmann=details['scalar_only_point_yukawa_Bargmann_upper_for_s_count'],minimum_required_bound_number_density_m3=n_req,
                assumed_accessible_site_density_m3=n_sites,occupancy_fraction_required=n_req/n_sites,
                assumed_free_mana_density_m3=free,assumed_loss_rate_s=loss,
                replenishment_required_per_m3_s=n_req*loss,
                required_capture_rate_coefficient_m3_s_unsaturated=n_req*loss/(free*n_sites),
                required_capture_rate_coefficient_m3_s_single_occupancy=(
                    n_req*loss/(free*(n_sites-n_req)) if n_req<n_sites else None)))
    write(O,'natural_abundance_requirements.json',{'mode':'conditional balance only; no measured capture, no environmental density prior; sites assumption for one possible host.',
        'no_capture_no_estimated_abundance':True,'geometric_samples':len(macro),'rows':abundance})
    make_plot(rows)
    print(json.dumps({'grid':len(rows),'counts':{k:v['count'] for k,v in checkpoint.items()},
        'anchor':common},indent=2))


if __name__=='__main__':
    main()
