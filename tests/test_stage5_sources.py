"""Analytic Coulomb kernels, source signs, parity and small-k checks."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.gauge_comparison import stage5_sources as v


class TestStage5Sources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mass=(1.,1.,1.)
        cls.q,cls.pot=v.s3.gauge_terms(*v.MODELS[1])
        cls.bank=v.s4.basis_bank(*v.MODELS[1],32,329)
        cls.b=v.data_stages(cls.bank,cls.mass,cls.q)
        cls.broken=v.data_stages(cls.bank,(1.,.9,1.1),cls.q)

    def test_basis_matches_independent_l0_and_l1(self):
        s,p,t0,t1,V0,V1,_=v.channel_matrices(self.bank,(0,1,2),self.mass,self.q)
        model=v.CoulombCG((0,1,2),self.mass,self.pot)
        os,oh,ot,_=model.kernels(self.bank,self.bank)
        ps,ph,_=v.s3.odd_blocks(model,self.bank,self.bank,0)
        assert_allclose(s,os,rtol=1e-11,atol=1e-11)
        assert_allclose(t0,ot,rtol=1e-10,atol=1e-11)
        assert_allclose(t0+V0.sum(axis=0),oh,rtol=1e-10,atol=1e-11)
        assert_allclose(p,ps,rtol=1e-11,atol=1e-11)
        assert_allclose(t1+V1.sum(axis=0),ph,rtol=1e-10,atol=1e-11)

    def test_hf_sign_and_dilation(self):
        a=v.verify(self.b,self.q,self.mass,epsilons=(.0003,))
        h=a['independent_ln_Z_central_difference'][0]
        self.assertLess(h['max_absolute_difference'],2e-5)
        self.assertGreater(h['minimum_same_state_overlap'],.999)
        self.assertLess(a['max_absolute_energy_scaling_error'],2e-7)

    def test_channel_independence_and_forbidden_uniform_elements(self):
        x=v.pack(self.b,self.q,self.mass)
        a=np.asarray(x['three_level']['scalar_source_matrices'])
        d=np.asarray(x['three_level']['gauge_z_dipole_matrices'])
        assert_allclose(a[:,0,1:],0,atol=1e-14)
        self.assertLess(np.max(abs(a[:,1,2])),1e-5)
        self.assertGreater(d[0,0,1],.5)
        self.assertGreater(d[1,0,2],.5)
        self.assertGreater(x['bright_source_singular_values'][-1],.5)
        broken=np.asarray(v.pack(self.broken,self.q,(1.,.9,1.1))['three_level']['scalar_source_matrices'])
        self.assertGreater(np.max(abs(broken[:,1,2])),.02)
        assert_allclose(broken[:,0,1:],0,atol=1e-14)

    def test_electrostatic_pair_source_finite_momentum(self):
        a,z=v.finite_q_ground_odd(self.b,self.q,self.mass,0.,radial_nodes=10,angular_nodes=8)
        assert_allclose(a,-self.b['V'][:,0,0],rtol=1e-8,atol=1e-10)
        assert_allclose(z,0.,atol=1e-10)
        a,z=v.finite_q_ground_odd(self.b,self.q,self.mass,.003,radial_nodes=10,angular_nodes=8)
        r,y=v.finite_q_ground_odd(self.b,self.q,self.mass,-.003,radial_nodes=10,angular_nodes=8)
        assert_allclose(a,r,rtol=1e-9)
        assert_allclose(z,-y,atol=1e-10)
        assert_allclose(z/.003,v.cross_density_slope(self.b,self.q,self.mass),rtol=.003,atol=1e-6)
        self.assertLess(np.max(abs(z[:,1])),1e-6)

    def test_parity_separated_order_reversal(self):
        a,c=v.parity_compare(.5,self.bank)
        b,d=v.parity_compare(1.,self.bank)
        self.assertGreater(a['energy']-c['energy'],.4)
        self.assertLess(b['energy']-d['energy'],-.4)
        self.assertLess(max(abs(a['dipole_z'][1]),abs(c['dipole_z'][0])),1e-6)

    def test_archived_source_schema(self):
        p=v.ROOT/v.OUTPUT
        if not p.is_file():
            self.skipTest('Source data not generated')
        d=json.loads(p.read_text())
        for rr,name in zip(d['cases'][:3],v.MODELS):
            self.assertEqual(rr['candidate'],name[0])
            self.assertEqual(rr['seed'],329)
            self.assertEqual(rr['mass_by_species'],[1.,1.,1.])
            self.assertTrue(all(rr['three_level']['state_below_exact_breakup']))
            a=np.asarray(rr['three_level']['scalar_source_matrices'])
            assert_allclose(a, -np.asarray(rr['three_level']['potential_channel_matrices']))
        for z in d.get('near_degeneracy_same_energy_control',[]):
            self.assertLess(abs(z['energy_splitting_Ritz']),1e-5)
            self.assertGreater(z['magnitude_channel_source_difference'],.5)


if __name__=='__main__':
    unittest.main()
