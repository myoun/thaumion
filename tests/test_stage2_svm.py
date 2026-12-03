"""Analytic checks for Stage II Gaussian matrix elements and exchange projection."""
import numpy as np
from numpy.testing import assert_allclose

from experiments.gauge_comparison import stage2_svm as s


def test_coulomb_ground_state_and_benchmark_matching():
    m=(1.,1.,1.)
    for label,eta in s.CASES:
        v=s.couplings(label,eta)
        assert_allclose(v.sum(axis=0),0.,atol=2e-14)
        assert_allclose(v[np.triu_indices(3,1)].min(),-3.)
    answer=s.run_case((0,1),m,s.couplings("I"),sizes=(8,24),trial_batch=20)
    exact=s.exact_dimer(1.,1.,-3.)
    lower, upper=exact-1e-9,exact+6e-5
    assert lower<=answer["final_energy_upper"]<=upper
    assert max(abs(row["virial_relative"]) for row in answer["basis_ladder"])<.003


def test_gaussian_star_coordinate_matrix_elements():
    # Particles 0 and 1. For u=exp(-a*r^2/2), <T>=3a/(4mu) and
    # <1/r>=2sqrt(a/pi). The code must give normalized unprojected S=1.
    m=(1.4,2.7,1.)
    mu=m[0]*m[1]/(m[0]+m[1])
    v=s.couplings("I")
    basis=np.array([[[2.4]]])
    model=s.CoulombCG((0,1),m,v)
    ov,h,t,r2=model.kernels(basis,basis,distances=True)
    a=basis.item()
    assert_allclose(ov,1.)
    assert_allclose(t,3*a/(4*mu))
    assert_allclose(h,t+2*v[0,1]*np.sqrt(a/np.pi))
    assert_allclose(r2,3/(2*a))


def test_projected_exchange_and_coulomb_dilation():
    model=s.CoulombCG((0,1,2,0,1,2),(1.,.8,.6),s.couplings("II",.5))
    rng=np.random.default_rng(229)
    basis=model.from_bonds(np.exp(rng.normal(size=(4,15))))
    ov,h,t,r2=model.kernels(basis,basis,distances=True)
    assert len(model.perm)==8
    assert_allclose(ov,ov.T,atol=1e-12)
    assert_allclose(h,h.T,atol=1e-10)
    assert float(np.linalg.eigvalsh(ov).min())>0
    f=1.7
    sq,hq,tq,r2q=model.kernels(f*f*basis,f*f*basis,distances=True)
    assert_allclose(sq,ov,atol=1e-12)
    assert_allclose(tq,f*f*t,atol=1e-10)
    assert_allclose(hq-tq,f*(h-t),atol=1e-10)
    assert_allclose(r2q,r2/f**2,atol=1e-10)
    p=model.perm[-1]
    swapped=p.T@basis@p
    s2,h2,_,_=model.kernels(basis,swapped)
    assert_allclose(ov,s2,atol=1e-11)
    assert_allclose(h,h2,atol=1e-10)


if __name__=="__main__":
    test_coulomb_ground_state_and_benchmark_matching()
    test_gaussian_star_coordinate_matrix_elements()
    test_projected_exchange_and_coulomb_dilation()
