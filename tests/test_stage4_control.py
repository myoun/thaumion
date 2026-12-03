"""Analytic and conditional-work tests for the projected stage IV treatment."""
import json
import math
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.gauge_comparison import stage4_control as c


class TestStage4Control(unittest.TestCase):
    def test_gaussian_d_state_hydrogen(self):
        q=c.qbench()
        self.assertAlmostEqual(q['hydrogen_D_lowest'],q['analytic'],places=9)
        self.assertLess(q['p_to_d_moment_absolute_error'],1e-9)

    def test_mass_reflection_and_gt0_forbidden_strength(self):
        lab,eta=c.CASES[1]
        forms=c.basis_bank(lab,eta,28,329)
        r=c.diagonalize(lab,eta,0.,forms)
        t=c.bright_ref(r,2)
        p=c.diagonalize(lab,eta,.08,forms)
        m=c.diagonalize(lab,eta,-.08,forms)
        P=np.diag([1,-1])
        assert_allclose(np.asarray(p['alpha']),P@np.asarray(m['alpha'])@P,rtol=2e-5,atol=1e-6)
        eq=c.track_targets(r,r,t,r['threshold'])
        ne=c.track_targets(p,r,t,p['threshold'])
        self.assertTrue(all(z['below_exact_breakup'] for z in ne))
        self.assertGreater(max(z['forbidden_to_allowed_oscillator_ratio'] for z in ne),1e-3)
        self.assertLess(max(z['forbidden_to_allowed_oscillator_ratio'] for z in eq),1e-8)

    def test_isolated_two_level_echo_control(self):
        e=np.array([0.,1.]);D=np.array([[[0.,1.],[1.,0.]]])
        net=dict(e=e,D=D,angular=np.array([0,1]),above=np.zeros(2,dtype=bool))
        T=110.;H=3.
        v,f=c.one_drive(net,1,0,1.,T,math.pi/4,.05)
        v*=np.exp(-1j*e*H)
        _,correct=c.one_drive(net,1,0,1.,T,math.pi/4,.05,phase=math.pi,offset=T+H,init=v)
        _,wrong=c.one_drive(net,1,0,1.,T,math.pi/4,.05,phase=0.,offset=T+H,init=v)
        self.assertLess(abs(f['target_population']-.5),.002)
        self.assertGreater(correct['ground_population'],.999)
        self.assertLess(wrong['ground_population'],.001)
        self.assertLess(abs(correct['energy_work_discrepancy']),.001)
        self.assertLess(correct['mean_work'],0)
        self.assertLess(correct['max_norm_error'],1e-8)

    def test_radiation_accounting_conserves_branch_weight(self):
        for lab,eta in c.CASES[1:]:
            B=c.basis_bank(lab,eta,26,329)
            case=c.diagonalize(lab,eta,0.,B,rank2=True)
            jj=c.bright_ref(case,2)
            for i, r in enumerate(c._radiative_report(case,jj)):
                self.assertAlmostEqual(sum(r['gauge_branch_fractions']),1.)
                self.assertGreaterEqual(r['E1_sum_over_m0_alpha0_5'],sum(r['direct_ground_E1_over_m0_alpha0_5']))
                self.assertLess(r['gauge_branch_fractions'][1-i],1e-8)
                surv=[x['probability'] for x in r['leading_E1_survival_for_fully_excited_hold']]
                self.assertTrue(all(x>y for x,y in zip(surv,surv[1:])))

    def test_report_invariants(self):
        dst=c.ROOT/c.PROPERTY
        p=dst/'reversible_transitions.json'
        if not p.is_file():
            self.skipTest("Generate Stage IV data to test output rows")
        data=json.loads(p.read_text())
        self.assertEqual(len(data['cases']),2)
        for case in data['cases']:
            for r in case['records']:
                self.assertLess(abs(r['dt_half_nominal_recovery']-r['restore_nominal_pi_compensation']['ground_population']),.001)
                self.assertTrue(all(x['residual_energy']>=0. for x in r['repeated_nominal_echo']))


if __name__=='__main__':
    unittest.main()
