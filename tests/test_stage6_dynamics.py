"""Stage VI independent COM, momentum, flux, and physical matching checks."""
import numpy as np
from numpy.testing import assert_allclose

from experiments.gauge_comparison.stage6_dynamics import (
    kg_run, physical_anchor, central_impulse_controls,
)
from experiments.gauge_comparison.stage6_dynamics_radiation import scalar_mapping
from experiments.gauge_comparison.stage5_capture import recoil


def test_closed_energy_momentum_and_reciprocity():
    a=kg_run(nx=256,dt=.02,end=16.,window=10.)
    b=kg_run(nx=256,dt=.01,end=16.,window=10.)
    c=kg_run(nx=512,dt=.01,end=16.,window=10.)
    for r in (a,b,c):
        assert r['max_global_energy_error']<1e-4
        assert r['max_global_momentum_error']<1e-11
        assert r['ordinary_final_total_increase']>1e-3
        assert r['final_balance']['p_support']==0.
        assert r['final_balance']['p_ordinary']!=0.
    assert b['max_global_energy_error']<a['max_global_energy_error']/3
    assert c['max_window_energy_flux_error']<b['max_window_energy_flux_error']/3
    assert_allclose(c['ordinary_final_total_increase'],b['ordinary_final_total_increase'],rtol=1e-5)


def test_fixed_support_and_zero_receiver_control():
    a=kg_run(nx=256,dt=.02,end=16.,fixed=True)
    b=kg_run(nx=256,dt=.02,end=16.,coupling=(.55,0.))
    assert a['final_balance']['E_ordinary_COM']==0.
    assert a['final_balance']['p_support']!=0.
    assert a['max_global_momentum_error']<1e-11
    assert a['ordinary_final_internal_increase']>1e-3
    assert b['ordinary_final_total_increase']==0.


def test_matched_static_conservative_partition():
    a=physical_anchor()
    assert_allclose(np.asarray(a['Q_ordinary_H'])/a['M_H_eV']*1e12,[.139265172,.924095005],rtol=1e-10)
    b=central_impulse_controls(a)
    assert b['U_final_eV']<b['U_initial_eV']<0
    assert_allclose(b['released_potential_energy_eV'],b['with_free_COM_exact_E_ordinary_eV']+b['with_free_COM_exact_E_mana_eV'],rtol=1e-12)
    assert b['step_refinements'][-1]['r_final_abs_error'] < b['step_refinements'][0]['r_final_abs_error']/50.


def test_physical_coupling_mapping_and_recoil_gate():
    eps=.0099995
    D,ordinary=scalar_mapping(eps,[1.,.2],[[1.,0.],[0.,1.]])
    K=np.array([[1.,eps,0.],[eps,1.,0.],[0.,0.,1.]])
    W=np.linalg.inv(K)
    for n in range(2):
        dz=np.diag([ordinary[n],float(n==0),float(n==1)])
        M=W@dz@W
        assert_allclose(-M[0,0]/W[0,0],[1.,.2][n])
        assert_allclose(np.diag(M)[1:]/np.diag(W)[1:],D[:,n])
    assert not recoil(1.,1000.,1.)['open']
    assert recoil(63.,1000.,1e-6)['open']
    assert recoil(63.,1000.,0.)['final_kinetic']>0.


if __name__=='__main__':
    test_closed_energy_momentum_and_reciprocity()
    test_fixed_support_and_zero_receiver_control()
    test_matched_static_conservative_partition()
    test_physical_coupling_mapping_and_recoil_gate()
