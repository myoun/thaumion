import numpy as np
from numpy.testing import assert_allclose

from experiments.gauge_comparison import stage3_clusters as s


def test_exact_cusp_and_backends():
    assert s.analytic_checks()['max_local_energy_error'] < 1e-13
    rng=np.random.default_rng(19)
    scale=0.7
    c=s.center(rng.normal(size=(5,6,3))*scale)
    g=s.Guide((0,1,2)*2,s.couplings('II',.5))
    logs,d,e=g(c)
    assert_allclose(d.sum(axis=1),0,atol=3e-14)
    direct=np.empty_like(d)
    for j in range(6):
        for k in range(3):
            shift=np.zeros_like(c)
            shift[:,j,k]=1e-6
            direct[:,j,k]=(g(s.center(c+shift))[0]-g(s.center(c-shift))[0])/(2e-6)
    assert_allclose(d,direct,atol=2e-8)
    assert np.isfinite(e).all() and np.isfinite(logs).all()


def test_structure_exchange_invariance_and_matching():
    x=np.array([[[0,.1,0],[0,.2,0],[0,-.2,0],[3,0,0],[3,.2,0],[3,-.2,0]]])
    x=s.center(x)
    r=[]
    for p in (list(range(6)),[3,1,5,0,4,2]):
        y=x[:,p,:]
        m=s._structure_init(6)
        rng=np.random.default_rng(250)
        s._record(y,m,rng)
        r.append(s._structure_finish(m,6))
    for k in ('species_com_radius','species_pair_distance'):
        assert r[0][k]==r[1][k]
    a,b=[row['minimum_cost_trimer_matching'] for row in r]
    assert_allclose(a['mean_within_triplet_pair_rms'],b['mean_within_triplet_pair_rms'])
    assert_allclose(a['mean_between_centroid_distance'],b['mean_between_centroid_distance'])
    assert a['mean_within_triplet_pair_rms']<.3 and a['mean_between_centroid_distance']>2.9


def test_dmc_smoke_and_structural_uncertainty():
    x=s.simulate(dict(candidate='I_rank1_matched',n=3,dt=.02,walkers=64,seed=151,
                      initial='compact',burn=1.6,sample=3.2,kind='smoke',structural=True))
    assert x['energy_mixed']<0 and x['rms_radius_mixed']>0
    assert .7<x['drift_acceptance']<=1.
    assert x['min_effective_walkers']>8
    assert x['structure']['mixed_estimator']
    a=x['structure']['minimum_cost_trimer_matching']
    assert abs(a['mean_within_triplet_pair_rms']-a['mean_random_within_triplet_pair_rms'])<1e-14
    assert a['mean_between_centroid_distance'] is None
    for group in ('species_com_radius','species_pair_distance'):
        for value in x['structure'][group].values():
            assert sum(value['counts'])<=value['normalization_count']


if __name__=='__main__':
    test_exact_cusp_and_backends()
    test_structure_exchange_invariance_and_matching()
    test_dmc_smoke_and_structural_uncertainty()
