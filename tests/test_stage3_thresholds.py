"""Stage III Hall--Post and refinement acceptance tests (stdlib unittest)."""
from fractions import Fraction as F
import json
from pathlib import Path
import unittest


from experiments.gauge_comparison.stage2_fragments import (
    FULL, exact_model, expand, hall_post, partitions,
)
from experiments.gauge_comparison.stage3_thresholds import certificate, optimize


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'results/gauge_comparison/few_body/refined_thresholds.json'


class ThresholdTests(unittest.TestCase):
    def test_exact_dimer_limit_from_below(self):
        _,v,_=exact_model(None)
        # 1/sqrt(2) is the exact singular boundary; use a rational interior vector.
        w=F(70710678,10**8)
        lo,piv=certificate((0,1),v,[(w,-w)])
        self.assertLessEqual(lo,F(-9,4))
        self.assertLess(float(F(-9,4)-lo),1e-7)
        self.assertTrue(all(t>0 for t in piv))

    def test_invalid_or_outside_cone_rejected(self):
        _,v,_=exact_model(None)
        for vector in [(F(2),F(-1)),(F(3,4),F(-3,4)),(F(0),F(0))]:
            with self.assertRaises(ValueError):
                certificate((0,1),v,[vector])

    def test_spectator_kinetic_improves_asymmetric_fragment(self):
        _,v,_=exact_model(None)
        species=expand((2,2,1))
        prior,_=hall_post(species,(F(1),)*3,v)
        lo,proof=optimize(species,v,prior)
        self.assertGreater(lo,prior+1)
        fresh,piv=certificate(species,v,proof['allocation_vectors'])
        self.assertEqual(fresh,lo)
        self.assertEqual(list(map(str,piv)),proof['exact_LDL_pivots'])

    def test_report_intervals_and_recertification(self):
        j=json.loads(DATA.read_text())
        for case in j['cases']:
            with self.subTest(case=case['candidate']):
                _,v,_=exact_model(case['eta'])
                rows=case['partitions']
                self.assertEqual({tuple(map(tuple,r['counts'])) for r in rows},set(partitions(FULL)))
                self.assertEqual(len(rows),65)
                for r in rows:
                    self.assertAlmostEqual(float(F(r['lower_exact'])),r['lower'],places=13)
                    self.assertGreaterEqual(r['lower'],r['stage2_lower']-1e-12)
                    self.assertLessEqual(r['upper'],r['stage2_upper']+1e-12)
                    self.assertLessEqual(r['lower'],r['upper'])
                self.assertEqual(min(F(r['lower_exact']) for r in rows),F(case['threshold_lower_exact']))
                self.assertEqual(min(r['upper'] for r in rows),case['threshold_upper'])
                frags={tuple(f['counts']):f for f in case['fragments']}
                for f in frags.values():
                    cert=f['certificate']
                    if cert['method']=='spectator-tilted-rank-one-rational-LDL':
                        lo,p=certificate(expand(f['species_representative']),v,cert['allocation_vectors'])
                        self.assertEqual(lo,F(f['energy_lower_exact']))
                    elif cert['method']=='attraction-components-sum':
                        lo=sum(F(frags[tuple(c)]['energy_lower_exact']) for c in cert['component_counts'])
                        self.assertEqual(lo,F(f['energy_lower_exact']))
                for p in rows:
                    self.assertEqual(sum(F(frags[tuple(v)]['energy_lower_exact']) for v in p['counts']),F(p['lower_exact']))


if __name__=='__main__':
    unittest.main()
