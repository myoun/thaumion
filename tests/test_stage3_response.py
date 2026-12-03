"""Analytic, symmetry, and output checks for Stage III dipole response."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.gauge_comparison import stage3_response as R


class ResponseChecks(unittest.TestCase):
    def test_general_hydrogen_benchmark_and_dipole_odd_ground(self):
        h=R._direct_hydrogen()
        assert_allclose(h['actual'],h['exact'],rtol=2e-5)
        self.assertLess(h['closure_relative_error'],1e-8)

    def test_weighted_charge_invariance_and_charged_cm_subtraction(self):
        for label,eta in R.CASES:
            q,v=R.gauge_terms(label,eta)
            species=(0,1,1,2)
            masses=np.array([1.7,.8,2.])
            D=R.charged_dipole(species,masses,q)
            x=np.array([2.1,6.4,2.8,-1.])
            m=masses[list(species)]
            cm=np.average(x,weights=m)
            assert_allclose((x[:-1]-x[-1])@D,(x-cm)@q[list(species)],atol=1e-13)
            model=R.CoulombCG(species,masses,v)
            exact=(q[list(species)].T/m)@q[list(species)]-np.outer(q[list(species)].sum(axis=0),q[list(species)].sum(axis=0))/m.sum()
            assert_allclose(2*D.T@model.g@D,exact,atol=2e-14)

    def test_hexamer_reflection_irreps_and_group_projectors(self):
        q,v=R.gauge_terms("II_rank2_eta_0.5",.5)
        species=(0,1,2,0,1,2); m=(1.,1.,1.)
        model=R.CoulombCG(species,m,v)
        D=R.charged_dipole(species,m,q)
        assert_allclose(R.reflection(model).T@D,D*np.array([1,-1]),atol=1e-13)
        for parity in (1,-1):
            P,w=R.parity_group(model,parity)
            self.assertEqual(len(P),16)
            self.assertEqual(len({tuple(x.ravel()) for x in P}),16)
            assert_allclose(w.sum(),1. if parity==1 else 0.)
        A=np.array([model.from_bonds(np.exp(np.sin(np.arange(15)+k))) for k in range(3)])
        for parity in (1,-1):
            S,H,asym=R.odd_blocks(model,A,A,parity)
            self.assertLess(asym,1e-10)
            self.assertGreater(np.min(np.linalg.eigvalsh(S)),-1e-11)
            assert_allclose(H,H.T,atol=1e-13)

    def test_retarded_and_imaginary_static_limit(self):
        row=dict(alpha_static=[[2.],[0.]],blocks=[dict(channels=[0],records=[dict(gap_Ritz=2.,dipole_z=[1.],
                 threshold_status='test')]),dict(channels=[1],records=[dict(gap_Ritz=1.,dipole_z=[2.],
                 threshold_status='test')])])
        X=R.susceptibility(row,np.array([0.,.5]),imaginary=True)
        assert_allclose(X[0],np.diag([1.,8.]))
        self.assertTrue(np.all(np.diag(X[0])>np.diag(X[1])))
        W=R.susceptibility(row,np.array([1.,2.]),eta=.02)
        self.assertTrue(np.all(np.diagonal(W.imag,axis1=1,axis2=2)>0))

    def test_projected_pulse_norm_and_energy_work(self):
        E=np.array([1.1,1.7,4.1]);d=np.array([.9,.1,.2])
        p,a=R.pulse(E,d,25.,E[0],.15,.02)
        q,b=R.pulse(E,d,25.,E[0],.15,.01)
        assert_allclose(p,q,atol=2.e-5)
        self.assertLess(a['norm_error'],1e-9)
        self.assertLess(abs(b['work']-b['internal_energy'])/b['internal_energy'],.002)
        self.assertGreater(q[0],.4)

    def test_output_static_verified_signatures(self):
        path=R.ROOT/R.PROPERTY/"static_response.json"
        if not path.is_file():
            self.skipTest("Run the response entry point to check output artifacts")
        data=json.loads(path.read_text())
        cases=data['cases']
        for label,_ in R.CASES:
            for n in (3,6):
                rows=[r for r in cases if r['candidate']==label and r['n']==n and len(set(r['species']))==3]
                self.assertTrue(rows)
                for r in rows:
                    last=r['ladder'][-1]
                    A=np.array(last['alpha_static'])
                    self.assertTrue(np.min(np.linalg.eigvalsh(A))>0)
                    self.assertLess(last['closure_max_branch_relative_error'],.001)
                    self.assertLess(last['trk_max_branch_relative_error'],.10)
                    if r['exact_BC_reflection_split']:
                        self.assertEqual(float(A[0,1]),0.)


if __name__=='__main__':
    unittest.main()
