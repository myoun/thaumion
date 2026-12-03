"""Stage VI scalar propagation, control Jacobian, and low-energy matching checks."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.gauge_comparison import stage6_portal as p


class TestStage6Portal(unittest.TestCase):
    def test_yukawa_and_positive_kinetics(self):
        K=np.eye(2); m=np.diag(p.MASS_SCALAR**2); r=2e-4
        expect=np.diag(np.exp(-r/p.HBARC*p.MASS_SCALAR)/(4*np.pi*r/p.HBARC))
        assert_allclose(p.scalar_green(r,K,m),expect,rtol=1e-12)
        assert_allclose(p.scalar_green(r,K,m,1e-12),expect,rtol=1e-11)
        with self.assertRaises(ValueError):
            p.scalar_green(r,np.diag([1,-1]),m)
        with self.assertRaises(ValueError):
            p.scalar_green(r,K,np.diag([1e-10,-1e-12]))
        C=np.array([[1.,.12],[.12,1.2]])
        q=p.scalar_green(r,C,m,1.6e-6)
        assert_allclose(q.T,q,rtol=1.e-12)
        assert_allclose(p.scalar_green(r,C,m,-1.6e-6),q.conj(),rtol=1.e-12)
        assert_allclose(p.scalar_green(r,C,np.zeros_like(C)),np.linalg.inv(C)/(4*np.pi*r/p.HBARC),rtol=1e-12)

    def test_canonical_transfer_and_rank_bottlenecks(self):
        J=np.array([[-2.6,-.65],[-.78,-3.3]])
        K=np.eye(2);m=np.diag(p.MASS_SCALAR**2)
        U=np.stack([p.A_IR,p.L_IR])
        R=p.transfer(J,p.MANA_DLN_Z.T*p.E0,U,K,m,p.R0)
        assert_allclose(R['total_transfer'],-U@p.scalar_green(p.R0,K,m)@p.MANA_DLN_Z.T*p.E0@J,rtol=1.e-13)
        self.assertEqual(2,R['numerical_rank'])
        one=p.transfer(J,np.array([[1.,.4]])*p.E0*1.e-12,U[:,:1],np.eye(1),m[:1,:1],p.R0)
        self.assertEqual(1,one['numerical_rank'])

    def test_qcd_heavy_threshold_matching_hydrogen_and_weak(self):
        q=p.qcd_ir();H=p.hydrogen_ir(q)
        s=q['computed_Lambda_nf_6543_eV'][-1]
        self.assertAlmostEqual(s/1e9,.332,places=9)
        fx=p.qcd_em_tradeoffs(q,H)
        assert_allclose(fx['analytic_per_eV'],fx['central_difference_per_eV'],atol=3e-20)
        assert_allclose(H['hydrogen_log_mass_derivative'],[1.39265172e-13,9.24095005e-13],rtol=1.e-8)
        assert_allclose(H['coarse_ratio_dln_per_eV'],0.)
        w=p.weak_demo(np.eye(2))
        G=w['GF_eV_neg2']; v=w['vev_v_from_tree_matching_eV']
        self.assertAlmostEqual(G*v*v,1/np.sqrt(2),places=12)

    def test_actual_joint_drive_is_positive_probabilities_and_sign(self):
        net=p.full_network(*p.ANCHOR_CASE,36,with_L2=False)
        r=p.source_jacobian(net,p.U0,.008,.05)
        self.assertEqual(2,r['source_svd']['numerical_rank'])
        S=np.asarray(r['J_channel_source_per_knob'])
        self.assertTrue(np.all(np.diag(S)<0.))
        for row in [r['working_state'],*[x['positive'] for x in r['sampled_trajectories']],*[x['negative'] for x in r['sampled_trajectories']]]:
            pops=[row['ground_population'],*row['bright_target_populations'],row['other_population']]
            self.assertTrue(min(pops)>=0)
            self.assertLess(abs(sum(pops)-1),1.e-8)
            self.assertLess(row['free_norm_error'],1.e-8)

    def test_archived_operating_point_and_comparison_norms(self):
        a=p.ROOT/p.PORT/'common_operating_point_response.json'
        if not a.is_file():
            self.skipTest('Run Stage VI portal to produce data')
        r=json.loads(a.read_text())
        k={x['structure']:x['rows'][0] for x in r['mixed_structures']}
        assert_allclose(k['II_two_scalar']['total_transfer'],
            [[1.1833174277068034e-24,5.589321842098467e-25],[5.027589393308812e-25,1.4479588594029313e-24]],rtol=.02)
        self.assertEqual(k['II_two_scalar']['numerical_rank'],2)
        for x in ('II_one_scalar','I_one_scalar','I_two_scalar'):
            self.assertEqual(k[x]['numerical_rank'],1)
        self.assertLess(r['step_time_matrix_difference_relative'],.002)
        self.assertTrue(all(x['held_carriers']['relative_to_primary_matrix_Frobenius']<.05 for x in r['refinements']))


if __name__=='__main__':
    unittest.main()
