"""Stage IV node, COM, projected local kinetic and matched budgets."""
import numpy as np
from numpy.testing import assert_allclose

from experiments.gauge_comparison.stage4_aggregation import (
    Trial, center, couplings, proposed_coordinates, projected_terms,
)


def test_every_fermionic_exchange_and_boson_projector():
    ferm=(False,True,True)
    n=12
    a,v,_=projected_terms(n,ferm)
    assert a.shape==(384,n)
    assert set(v)=={-1.,1.}
    for tr in a:
        assert all(np.array_equal(np.sort(tr[species::3]),np.arange(4)) for species in range(3))
    trial=Trial(n,couplings('II',.5),ferm,'partial',1.,.6,.25,3.6)
    rng=np.random.default_rng(423)
    x=center(rng.normal(size=(8,n,3)))
    ref=trial(x)
    swap=x.copy()
    swap[:,[1,7]]=swap[:,[7,1]]
    assert_allclose(trial(swap),ref,atol=1e-11)
    swap=x.copy(); swap[:,[0,3]]=swap[:,[3,0]]
    assert_allclose(trial(swap),ref,atol=1e-11)
    assert_allclose(trial(swap,True)[0],trial(x,True)[0],atol=1e-9)


def test_local_energy_independent_finite_difference():
    rng=np.random.default_rng(532)
    for n,fam,norient in ((6,'compact',1),(9,'partial',1),(9,'compact',3),(6,'separated',1)):
        x=center(rng.normal(size=(5,n,3)))
        t=Trial(n,couplings('II',1.),(True,True,True),fam,.9,.5,.6,2.1,norient=norient)
        f=t(x)
        loc,p,node=t(x,True)
        assert (node>1e-7).all()
        lap=np.zeros(len(x))
        eps=2e-4
        for i in range(n):
            for j in range(3):
                shift=np.zeros_like(x); shift[:,i,j]=eps
                plus=t(center(x+shift))-f
                minus=t(center(x-shift))-f
                lap+=(np.expm1(plus)+np.expm1(minus))/eps**2
        assert_allclose(loc,p-.5*lap,atol=3e-5)


def test_matched_optimization_uses_distinct_trials():
    for n in (6,9,12):
        for fam in ('compact','partial','separated'):
            x=proposed_coordinates(('I_rank1_matched',1.,n,'fermion_ABC',fam))
            assert len(x)==8
            assert len({(r['a'],r['b'],r['length']) for r in x})==8


if __name__=='__main__':
    test_every_fermionic_exchange_and_boson_projector()
    test_local_energy_independent_finite_difference()
    test_matched_optimization_uses_distinct_trials()
