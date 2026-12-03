"""Acceptance checks for the Stage IV mass/threshold artifacts."""
from fractions import Fraction as F
import json
from pathlib import Path
import unittest

from experiments.gauge_comparison.stage2_fragments import FULL, _attraction_components, exact_model, expand, partitions
from experiments.gauge_comparison.stage4_mass_thresholds import (
    ANALYSIS, MASS_GRID, RAW, THRESH, certificate, optimize
)

ROOT=Path(__file__).resolve().parents[1]


class MassThresholdTests(unittest.TestCase):
    def test_exact_unequal_mass_dimer_interior_certificate(self):
        _,v,_=exact_model(None)
        w=F(55901699,10**8)
        L,piv=certificate((0,1),(4,1,1),v,[(w,-w)])
        self.assertLessEqual(L,F(-18,5))
        self.assertLess(float(F(-18,5)-L),1e-7)
        self.assertGreater(piv[0],0)
        with self.assertRaises(ValueError):
            certificate((0,1),(4,1,1),v,[(F(3,5),F(-3,5))])

    def test_unequal_mass_optimized_certificate_is_independently_replayable(self):
        _,v,_=exact_model(.5)
        species=expand((2,2,1))
        L,proof=optimize(species,(10,1,1),v)
        self.assertEqual(proof['method'],'tilted-rank-one-rational-LDL')
        cert,piv=certificate(species,(10,1,1),v,proof['allocation_vectors'])
        self.assertEqual(L,cert)
        self.assertEqual(proof['exact_LDL_pivots'],list(map(str,piv)))

    def test_full_partition_sets_and_interval_direction(self):
        x=json.loads((ROOT/THRESH).read_text())
        self.assertEqual(len(x['cases']),12)
        self.assertEqual(set(c['m_A_over_m_B'] for c in x['cases']),set(MASS_GRID))
        pset=set(partitions(FULL))
        for c in x['cases']:
            with self.subTest(candidate=c['candidate'],ma=c['m_A_over_m_B']):
                _,v,_=exact_model(c['eta'])
                observed=set(tuple(map(tuple,r['counts'])) for r in c['partitions'])
                self.assertEqual(observed,pset)
                by={tuple(f['counts']):f for f in c['fragments']}
                for f in by.values():
                    proof=f['proof']
                    if proof['method']=='tilted-rank-one-rational-LDL':
                        low,_=certificate(expand(f['symmetry_representative']),
                                          (c['m_A_over_m_B'],1,1),v,proof['allocation_vectors'])
                        self.assertEqual(low,F(f['lower_exact']))
                    self.assertLessEqual(f['lower'],f['upper']+1e-12)
                for r in c['partitions']:
                    floors=sum(F(by[tuple(t)]['lower_exact']) for t in r['counts'])
                    self.assertEqual(floors,F(r['lower_exact']))
                    self.assertLessEqual(r['lower'],r['upper']+1e-12)
                channels=c['channels']['all']
                self.assertEqual(c['stability_certified'],c['hexamer_upper']<channels['lower'])
                self.assertAlmostEqual(c['gap_lower_from_rational_threshold'],channels['lower']-c['hexamer_upper'])
                self.assertAlmostEqual(c['numerical_margin_to_threshold_upper'],channels['upper']-c['hexamer_upper'])

    def test_every_unequal_mass_connected_fragment_got_ritz(self):
        raw=json.loads((ROOT/RAW).read_text())['jobs']
        lookup={(r['candidate'],r['m_A_over_m_B'],tuple(r['counts'])):r for r in raw}
        x=json.loads((ROOT/THRESH).read_text())
        for c in x['cases']:
            _,v,_=exact_model(c['eta'])
            for f in c['fragments']:
                if (c['m_A_over_m_B']>1 and sum(f['counts'])>=3
                        and len(_attraction_components(expand(f['counts']),v))==1):
                    self.assertTrue(f['explicit_ritz'])
                if f['explicit_ritz']:
                    self.assertIn((c['candidate'],c['m_A_over_m_B'],tuple(f['symmetry_representative'])),lookup)
            steps=c['hexamer_ritz_ladder']
            for a,b in zip(steps,steps[1:]):
                self.assertLessEqual(b['energy_upper'],a['energy_upper']+3e-7)
        self.assertEqual(len(json.loads((ROOT/ANALYSIS).read_text())['cases']),12)

if __name__=='__main__':
    unittest.main()
