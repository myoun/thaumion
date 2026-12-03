import json
import sys
from pathlib import Path
import unittest

import numpy as np

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/"results/gauge_comparison"
sys.path.insert(0,str(BASE/"experiments/gauge_comparison"))
from stage2_interactions import charge_data, dispersion, LABELS


def read(path):
    return json.loads((ROOT/path).read_text())


class Stage2(unittest.TestCase):
    def test_all_channels_include_charged_partitions(self):
        cases=read("few_body/fragmentation_thresholds.json")["cases"]
        self.assertEqual(len(cases),5)
        for z in cases:
            self.assertEqual(len(z["partitions"]),65)
            self.assertEqual(len(z["fragments"]),25)
            for d in z["partitions"]:
                self.assertTrue(np.all(np.sum(d["counts"],axis=0)==[2,2,2]))
                self.assertLessEqual(d["lower"],d["upper"]+1e-9)
            self.assertTrue(any(x["has_charged_fragments"] for x in z["partitions"]))
            self.assertAlmostEqual(z["threshold_lower"],min(r["lower"] for r in z["partitions"]))
            self.assertAlmostEqual(z["threshold_upper"],min(r["upper"] for r in z["partitions"]))

    def test_charge_normalization(self):
        for label in LABELS:
            q,gamma,V=charge_data(label)
            self.assertTrue(np.all(q.sum(0)==0))
            self.assertGreater(gamma.min(),0.)
            self.assertAlmostEqual(V[np.triu_indices(3,1)].min(),-3.)

    def test_dispersion_and_polarization(self):
        # One transition with z-dipole 1, E=2, gives 6/(2+2).
        d=dispersion([2.],[[1.]],[1.])
        self.assertAlmostEqual(d["c6_nonretarded"],1.5)
        self.assertAlmostEqual(d["frequency_integral"],1.5)
        rows=read("summary_stage2.json")["cases"]
        for i,row in enumerate(rows):
            self.assertGreater(row["c6_nonretarded"],0.)
            self.assertEqual(len(row["response_eigenvalues"]),1 if i==0 else 2)
            self.assertGreater(min(row["response_eigenvalues"]),0.)
            self.assertEqual(row["strict_stability_proven"],
                             row["six_energy_upper"]<row["threshold_rigorous_lower"]-1e-8)

    def test_small_and_large_R_limits(self):
        for row in read("chemistry/trimer_interactions.json")["rows"]:
            self.assertGreater(row["frozen_contact_repulsion"],0.)
            p=row["frozen_product"]
            self.assertLess(np.max(np.abs(np.array(p["potential"])[np.array(p["radius"])>=20])),1e-7)
            self.assertLess(row["max_k_quadrature_difference"],3e-7)


if __name__=="__main__":
    unittest.main()
