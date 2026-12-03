import unittest

import numpy as np

from experiments.gauge_comparison.stage2_svm import couplings
from experiments.gauge_comparison.stage3_statistics import coefficient, configurations, integrals
from experiments.gauge_comparison.stage3_fermion_vmc import Trial, _center


class Stage3Statistics(unittest.TestCase):
    def test_gaussian_coulomb_moments_and_spin(self):
        j, k = integrals(4)
        np.testing.assert_allclose(j,integrals(8)[0],atol=1e-12)
        np.testing.assert_allclose(k,integrals(8)[1],atol=1e-12)
        self.assertAlmostEqual(j[0,0],np.sqrt(2/np.pi),places=13)
        self.assertAlmostEqual(k[0,1],j[0,0]/6,places=13)
        assert np.allclose(j.diagonal(),k.diagonal())
        occ=(configurations(2,1)[0],)*3
        g=couplings('II',.5)
        self.assertEqual(coefficient(occ,g),coefficient(occ,g,(False,)*3))

    def test_cusp_exact_dimer(self):
        t=Trial((((0,0),),((0,0),),()),(True,True,True),couplings('I'),0.,0.)
        x=_center(np.random.default_rng(81).normal(size=(30,2,3)))
        e,_=t.evaluate(x,True)
        np.testing.assert_allclose(e,-9/4,atol=2e-13)

    def test_local_energy_matches_independent_laplacian(self):
        occ=(configurations(4,4)[0],configurations(4,3)[0],configurations(4,2)[0])
        g=couplings('II',2.)
        t=Trial(occ,(True,)*3,g,.385,.64)
        x=_center(np.random.default_rng(176).normal(size=(7,12,3)))
        e,_=t.evaluate(x,True)
        v=(t.g/np.linalg.norm(x[:,t.i]-x[:,t.j],axis=2)).sum(axis=1)
        h=2.8e-4
        ld=t.evaluate(x)
        lap=np.zeros(len(x))
        for i in range(12):
            for j in range(3):
                step=np.zeros_like(x);step[:,i,j]=h
                lp,lm=t.evaluate(_center(x+step)),t.evaluate(_center(x-step))
                lap+=(np.expm1(lp-ld)+np.expm1(lm-ld))/h**2
        np.testing.assert_allclose(e,v-.5*lap,rtol=0,atol=3e-5)


if __name__=='__main__':
    unittest.main()
