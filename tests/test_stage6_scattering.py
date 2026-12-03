"""Acceptance tests for Stage VI Study D numerical projection."""
from fractions import Fraction as F
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.gauge_comparison.stage6_scattering import (
    ALPHA, ME, MIX, calibrate, radial, smooth, kcot
)

ROOT=Path(__file__).resolve().parents[1]


class ScatteringTests(unittest.TestCase):
    def test_free_and_exact_bound_virtual_calibration(self):
        t=calibrate()
        self.assertLess(t['free_a_abs_error'],1e-12)
        for k in ('bound','virtual'):
            self.assertLess(abs(t[k]['kappa_exact']-t[k]['kappa_Jost']),3e-8)
            self.assertLess(abs(t[k]['a_exact']-t[k]['a_computed']),2e-6)
        self.assertGreater(t['bound']['a_exact'],0.)
        self.assertLess(t['virtual']['a_exact'],0.)

    def test_positive_hard_core_scattering_length_is_not_binding(self):
        # Free exterior with Dirichlet wall. It is a nonnegative Hamiltonian.
        rwall=1.7
        x=12.
        y,_=radial(lambda r:0.,rwall,x,0.,[0.,1.])
        self.assertAlmostEqual(x-y[0]/y[1],rwall,places=12)
        k=.04
        yy,_=radial(lambda r:0.,rwall,x,k*k,[0.,1.])
        self.assertAlmostEqual(kcot(yy,k,x),-k/np.tan(k*rwall),places=12)

    def test_output_has_physical_units_and_positive_kinetic_form(self):
        a=json.loads((ROOT/MIX/'low_energy_scattering.json').read_text())
        self.assertEqual(len(a['cases']),2)
        for r in a['cases']:
            self.assertGreater(np.linalg.eigvalsh(r['source']['gauge_K']).min(),0.)
            expected=1.973269804e-7/(ME*ALPHA)
            self.assertAlmostEqual(r['source']['physical_constants']['length_unit_m'],expected,places=20)
            self.assertEqual(len(r['threshold_audit']['all_51_partitions']),51)
            for p in r['threshold_audit']['all_51_partitions']:
                self.assertAlmostEqual(float(F(p['lower_exact'])),p['lower'],places=12)
            self.assertLess(r['combined']['a_refinement_52_vs_42_relative'],5e-4)
            self.assertLess(smooth(.5,1,1.5),1e-15)
            self.assertEqual(r['scalar']['point_source_only_beyond_overlap'],True)

    def test_common_anchor_bargmann_and_tuned_boundary_control(self):
        a=json.loads((ROOT/MIX/'low_energy_scattering.json').read_text())['cases'][0]
        self.assertEqual(a['source']['eta'],1.)
        self.assertTrue(a['candidate_conditional_no_s_bound_Bargmann'])
        self.assertLess(a['Bargmann_upper_contributions']['total_bound'],1.)
        self.assertFalse(any(p['kind']=='bound' for p in a['combined']['searched_poles']))
        self.assertTrue(a['threshold_audit']['electromagnetic_transfer_or_rearrangement_threshold_resolved'])
        extremes=a['controls']['near_pole_tuned_boundary_not_prediction']
        self.assertTrue(any(p['kind']=='virtual' for p in extremes[0]['predicted_pole_list_for_that_BC']))
        self.assertTrue(any(p['kind']=='bound' for p in extremes[1]['predicted_pole_list_for_that_BC']))

if __name__=='__main__':
    unittest.main()
