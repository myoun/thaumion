"""Stage V Study C acceptance and independent certificate replay."""
from fractions import Fraction as F
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.gauge_comparison.stage4_mass_thresholds import certificate
from experiments.gauge_comparison.stage5_mixed import (
    ALL, OUT, REAL, TOY, breaks, calibrated_portal, masses
)


class MixedPortalTests(unittest.TestCase):
    def test_partition_count_and_uniqueness(self):
        b=[p for p in breaks(ALL) if len(p)>1]
        self.assertEqual(len(b),51)
        for p in b:
            self.assertEqual(tuple(sorted(i for block in p for i in block)),ALL)
        self.assertIn(((0,1),(2,3,4)),b)

    def test_calibrated_positive_invariant_rational_gram(self):
        for eta,ax in ((None,0),(.5,0),(1.,1)):
            G,d=calibrated_portal(eta,F(1,2),axis=ax)
            self.assertEqual(G[0][1],F(-1))
            self.assertEqual(sum(G[0][i] for i in (2,3,4)),F(0))
            self.assertGreater(np.linalg.eigvalsh(d['K']).min(),0.)
            self.assertLess(d['basis_invariance_max_abs_error'],1e-12)
            self.assertTrue(all(G[0][i]==-G[1][i] for i in (2,3,4)))

    def test_mu_matched_physical_control(self):
        for setup in (TOY,REAL):
            mp,me,*_=masses(setup)
            self.assertEqual(mp*me/(mp+me),F(1))
        mp,me,*_=masses(REAL)
        self.assertGreater(mp/me,1800)

    def test_output_reconstructs_partitions_and_exact_certificates(self):
        root=Path(__file__).resolve().parents[1]
        raw=json.loads((root/OUT/'stage5_mixed_summary.json').read_text())
        self.assertGreaterEqual(len(raw['cases']),12)
        for c in raw['cases']:
            md=c['gauge']
            mm=masses(c['mass_setup'])
            v=tuple(tuple(F(x) for x in r) for r in md['pair_coefficients_exact'])
            fr={r['label']:r for r in c['fragment_intervals']}
            a=c['systems']['peABC']
            self.assertEqual(len(a['partitions']),51)
            self.assertTrue(c['systems']['pABC']['distinct_trial_solver_executed'])
            self.assertTrue(c['systems']['eABC']['distinct_trial_solver_executed'])
            for r in fr.values():
                cert=r['proof']
                if cert['method']=='tilted-rank-one-rational-LDL':
                    lo,p=certificate(tuple(r['indices']),mm,v,cert['allocation_vectors'])
                    self.assertEqual(lo,F(r['lower_exact']))
                self.assertLessEqual(r['lower'],r['upper']+1e-10)
            for p in a['partitions']:
                self.assertEqual(sum(F(fr[z]['lower_exact']) for z in p['parts']),F(p['lower_exact']))
                self.assertLessEqual(p['lower'],p['upper']+1e-10)
            self.assertEqual(min(x['lower'] for x in a['partitions']),a['threshold_lower'])
            self.assertEqual(min(x['upper'] for x in a['partitions']),a['threshold_upper'])
            if c['portal_c']==0:
                self.assertTrue(a['zero_portal_exact_no_mixed_binding'])
                for h in c['products']['peABC']['widths']:
                    self.assertLess(abs(h['cross_expectation']),5e-7)
                self.assertFalse(a['strict_bound'])

if __name__=='__main__':
    unittest.main()
