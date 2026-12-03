"""Detailed-balance, kinetic, and charge checks on Stage VII A1/A2."""
import numpy as np
from numpy.testing import assert_allclose
from experiments.gauge_comparison import stage7_recombination as r


def test_stobbe_milne_thermal_detailed_balance():
    mu=r.ME*.5
    for T in (.001,.1,1.,10.,1000.):
        a=r.pair_rate(mu,3*r.ALPHA,2*r.ALPHA,T)
        assert a['relative_error_quadratures']<1e-7
        assert a['relative_error_independent_detailed_balance']<1e-10
        assert a['k_blackbody_stimulated_m3_s']>=a['k_spontaneous_m3_s']
        if a['blackbody_photoionization_s_inverse']>0:
            assert_allclose(np.log(a['blackbody_photoionization_s_inverse'])+a['log_Saha_m3'],
                            np.log(a['k_blackbody_stimulated_m3_s']),rtol=1e-12,atol=1e-12)


def test_thermal_low_T_asymptote_and_unitarity():
    mu=.5*r.ME; ab=2*r.ALPHA; ar=3*r.ALPHA
    a=r.HBARC/(mu*ab)
    B=.5*mu*ab**2
    limit=r.CLIGHT*a*a*ar*ab**3*np.exp(-4)*(512*np.pi**2/3)*np.sqrt(B/np.pi)
    T=1e-5
    z=r.pair_rate(mu,ab,ar,T)
    assert_allclose(z['k_spontaneous_m3_s']*np.sqrt(T),limit,rtol=3e-7)
    assert_allclose(r._elastic_unitarity(mu,.5)/r._elastic_unitarity(mu,2.),2.)
    assert _formal_finite_capture(z,r._elastic_unitarity(mu,T))


def _formal_finite_capture(R,U):
    return 0<R['k_spontaneous_m3_s']<U


def test_network_species_conservation_and_missing_BC():
    m=r.model('I_rank1_matched',1.)
    cs=r.reaction_channels(m)
    assert [c['pair'] for c in cs if c['supported_Coulomb_dimer']]==['AB','AC']
    x=r.reactions(m,cs)
    S=np.array(x['forward_reaction_columns'])
    N=np.array(x['xyz_constituent_totals_rows'])
    assert not np.count_nonzero(N@S)
    assert np.max(abs(np.array(x['conserved_gauge_charge_per_species'])@S))<1e-12
    for c in cs:
        if c['supported_Coulomb_dimer']:
            assert c['ABC_second_step']['Q_release_interval_eV_at_zero_collision'][0]>0
            assert not c['ABC_second_step']['controlled_ABC_rate']


def test_one_channel_logistic_and_equilibrium_extremes():
    ch=[dict(pair='AB',labels=[0,1,2],supported_Coulomb_dimer=True)]
    rate=[dict(T_eV=1.,k_spontaneous_m3_s=1e-20)]
    z=r._binary_case(ch,rate,1e8,1e12,False)
    assert_allclose(z['dimers_normalized'][-1],[.5],rtol=8e-8)
    assert_allclose(z['free_normalized'][-1],[.5,.5,1.],rtol=8e-8)
    m=r.model('I_rank1_matched',1.)
    c=r.composition_matrix(r.reaction_channels(m))
    x,res=r.equilibrate([0.,0.,0.,6000.,6000.],c[:,:-1])
    assert res<1e-8
    assert_allclose(x,[0.,.5,.5,.5,.5],atol=1e-7)
    x,res=r.equilibrate([0.,0.,0.,6000.,6000.,9100.],c)
    assert res<1e-8
    assert_allclose(x[-1],1.,atol=1e-7)


if __name__=='__main__':
    test_stobbe_milne_thermal_detailed_balance()
    test_thermal_low_T_asymptote_and_unitarity()
    test_network_species_conservation_and_missing_BC()
    test_one_channel_logistic_and_equilibrium_extremes()
