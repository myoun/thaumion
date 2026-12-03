"""Conservation and selection checks for Stage V C-5."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad

from experiments.gauge_comparison import stage5_capture as s


def test_exact_recoil_and_opening_threshold():
    for Q,M,m in [(.01,90.,0.),(.24,12.,.12),(3.,.8,2.1),(2e-20,1e9,0.)]:
        a=s.recoil(Q,M,m)
        assert a['open']
        assert_allclose(a['emitted_energy']+a['final_kinetic'],Q,rtol=8e-15,atol=1e-30)
        assert_allclose(a['momentum']**2,
                        (a['emitted_energy']-m)*(a['emitted_energy']+m),rtol=3e-13)
    assert not s.recoil(1.,300.,1.)['open']
    assert s.recoil(1.,300.,1.)['threshold_equal']
    assert not s.recoil(.989,300.,1.)['open']
    assert s.kinetic_threshold_mediator(1.,.25)==.75
    assert s.kinetic_threshold_mediator(.1,1.)==0.


def test_coulomb_analytic_vs_independent_radial_solution():
    for k in (.22,1.1):
        assert_allclose(s.coulomb_e1_analytic(k),s.coulomb_e1_quadrature(k),rtol=5e-8)
        assert_allclose(s.hydrogenic_photoionization_scaled(k,s.coulomb_e1_analytic(k)),
                        s.hydrogenic_stobbe_scaled(k),rtol=1e-13)
    # Y_00 cos(theta) Y_10 integrates to 1/sqrt(3); s→s dipole zero.
    assert_allclose(quad(lambda z: np.sqrt(3)*z*z/2,-1,1)[0],1/np.sqrt(3))
    assert_allclose(quad(lambda z: z/2,-1,1)[0],0,atol=1e-13)


def test_yukawa_grid_and_scalar_selection():
    a=s.yukawa_case(2.7,.5,.0105,75.,3e-10,.08)
    b=s.yukawa_case(2.7,.5,.002625,115.,2e-11,.058)
    assert b['E_bound_in_E_unit']<0
    assert abs(b['bound_continuum_s_identity_overlap'])<abs(a['bound_continuum_s_identity_overlap'])*.1
    assert_allclose(b['E1_radial_delta_k'],b['E1_radial_acceleration_check_delta_k'],rtol=3e-4)
    assert abs(b['scalar_monopole_equal_couplings_yield_operator_matrix'])>0.
    assert b['scalar_dipole_equal_couplings_operator_matrix']==0.
    assert b['kinematics']['massless']['open']
    assert not b['kinematics']['same_mass_mediator']['open']


def test_rigid_dipole_basis_invariance_and_neutrality():
    J=np.array([[+1.,0.],[-1.,0.],[0.,+2.],[0.,-1.],[0.,-1.]])
    K=np.array([[1.,.3],[.3,1.]])
    eye=np.array([[1.0,.4],[-.1,1.3]])
    case=dict(masses=[2,2,1,1,1],gauge=dict(K=K,bare_current_matrix_dimensionless=J))
    a=s.entrance_dipole_diagnostic(case,['p','ABC'])
    case['gauge']=dict(K=eye.T@K@eye,bare_current_matrix_dimensionless=J@eye)
    b=s.entrance_dipole_diagnostic(case,['p','ABC'])
    assert a['invariant_relative_dipole_squared']>0
    assert_allclose(a['invariant_relative_dipole_squared'],b['invariant_relative_dipole_squared'])
    d=s.entrance_dipole_diagnostic(case,['pe','ABC'])
    assert d['both_rigid_clusters_neutral']
    assert_allclose(d['invariant_relative_dipole_squared'],0.,atol=1e-20)


def test_exact_free_mixed_dimer_capture_normalization():
    J=np.array([[1.,0.],[-1.,0.],[-.01,1.],[+.01,-.5],[0.,-.5]])
    G=J@J.T
    mixed=dict(cases=[dict(masses=[2,2,1,1,1],
                          gauge=dict(K=np.eye(2),bare_current_matrix_dimensionless=J,
                                     pair_coefficients_exact=[[str(v) for v in row] for row in G]))])
    out=s.exact_mixed_dimers(mixed)['cases']
    assert {z['pair'] for z in out}=={'pA','eB'}
    a=next(z for z in out if z['pair']=='pA')
    assert_allclose(a['binding_in_m0_alpha_EM_squared'],(.01**2)/3)
    for z in out:
        for r in z['points']:
            assert_allclose(r['inclusive_E1_capture_sigma_over_alpha_EM_cubed_a_ref_squared'],
                            r['ordinary_aligned_E1_capture_sigma_over_alpha_EM_cubed_a_ref_squared']+
                            r['orthogonal_vector_E1_capture_sigma_over_alpha_EM_cubed_a_ref_squared'])


def test_mixed_channel_does_not_turn_apparent_gap_into_Q():
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/'mixed.json'
        mix={'cases':[
            {'portal_c':.01,'systems':{'peABC':{'energy_upper':-7.,'threshold_lower':-8.,
                                               'threshold_upper':-6.,'strict_bound':False}}},
            {'portal_c':.5,'systems':{'pABC':{'energy_upper':-7.,'threshold_lower':-6.5,
                                             'threshold_upper':-6.,'strict_bound':True}}},
            {'portal_c':0.,'systems':{'eABC':{'energy_upper':-6.1,'threshold_lower':-6.5,
                                             'threshold_upper':-6.,'strict_bound':False}}}]}
        p.write_text(json.dumps(mix))
        a,b,c=s.actual_channels(p)['cases']
        assert a['status']=='mixed_bound_state_not_established' and a['apparent_upper_minus_upper']==1.
        assert a['absolute_emission_kinematic_Q'] is None
        assert b['status']=='certified_level_only_rate_unproven'
        assert b['strict_release_lower_any_two_cluster_channel']==.5
        assert c['status']=='factorized_ordinary_mana_no_mixed_capture'
        assert not s.actual_channels(p)['capture_rates_available']


if __name__=='__main__':
    test_exact_recoil_and_opening_threshold()
    test_coulomb_analytic_vs_independent_radial_solution()
    test_yukawa_grid_and_scalar_selection()
    test_rigid_dipole_basis_invariance_and_neutrality()
    test_exact_free_mixed_dimer_capture_normalization()
    test_mixed_channel_does_not_turn_apparent_gap_into_Q()
