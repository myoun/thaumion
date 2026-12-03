import unittest
import numpy as np

from experiments.gauge_comparison.stage4_portals import (
    mixing, physical_couplings, interaction_response, radial_runs, H_imaginary_response,
)


class Portals(unittest.TestCase):
    def test_canonical_and_basis_invariant(self):
        q=np.array([[2.,0.],[-1.,2.],[-1.,-2.]])
        for eps in [(-.05,.2),(0.,.01),(0.,0.)]:
            k,w,c=mixing(eps)
            np.testing.assert_allclose(c@k@c.T,np.eye(3),atol=2e-15)
            s=1-np.dot(eps,eps)
            np.testing.assert_allclose(w[0,1:],-np.array(eps)/s,atol=2e-15)
            g=physical_couplings(eps,q)
            assert abs(sum(g[0,1:]))<5e-15
        assert physical_couplings((0.,.01),q)[0,1]==0
        with self.assertRaises(ValueError):
            mixing((.8,.6))

    def test_toy_observables_rank(self):
        self.assertEqual([r['rank'] for r in interaction_response()['rows']],[1,2,1,4])

    def test_hydrogen_resolvent(self):
        ans=H_imaginary_response([0.,1.,10.,100.],40,.01)
        self.assertAlmostEqual(ans[0],4.5,places=3)
        self.assertTrue(np.all(np.diff(ans)<0))
        self.assertAlmostEqual(ans[-1]*1e4,1.,places=2)

    def test_both_thresholds_and_box_enlargement(self):
        yy,hh=radial_runs()
        for a,t in [(yy,1.6798077734),(hh,2.1965244047)]:
            self.assertAlmostEqual(a['threshold'][-1]['lambda_zero_slope'],t,places=7)
            self.assertGreater(a['samples'][2]['box_ladder'][-1]['energy'],0)
            self.assertLess(a['samples'][3]['box_ladder'][-1]['energy'],0)


if __name__=='__main__':
    unittest.main()
