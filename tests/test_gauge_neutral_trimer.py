import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("neutral_trimer", ROOT/"experiments/gauge_comparison/neutral_trimer.py")
mod=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


class NeutralTrimer(unittest.TestCase):
    def test_hydrogen_reference(self):
        d=mod.hydrogen_benchmark()
        self.assertLess(d["energy_upper"]-d["exact"],1e-6)

    def test_equal_mass_dimer_threshold(self):
        self.assertEqual(mod.threshold((1.,1.,1.),np.array([-2.,-2.,-3.])),
                         {"AB":-1.,"AC":-1.,"BC":-2.25})
        self.assertEqual(mod.threshold((1.,1.,1.),np.array([-3.,-3.,1.5]))["BC"],0.)

    def test_kernel_normalization_and_free_kinetic(self):
        s,h,t,r2=mod.kernels(np.eye(2)[None],(1.,1.,1.),np.zeros(3))
        self.assertAlmostEqual(s.item(),1.)
        self.assertAlmostEqual(t.item(),2.625)
        self.assertAlmostEqual(h.item(),t.item())

    def test_stability_and_basis_convergence(self):
        out=json.loads((ROOT/"results/gauge_comparison/few_body/neutral_trimer.json").read_text())
        rows=[r for r in out["cases"] if r["masses"][2]==1]
        self.assertEqual(len(rows),10)
        for r in rows:
            self.assertTrue(r["stability_certified"])
            self.assertTrue(r["single_gaussian_stability_certified"])
            self.assertLess(r["binding_gap_lower_bound"]*-1,0)
            ladder=r["basis_ladder"]
            self.assertLess(abs(ladder[-1]["energy_upper"]-ladder[-2]["energy_upper"]),.01)
            self.assertLess(abs(ladder[-1]["virial_relative"]),.01)
        for label in {r["candidate"] for r in rows}:
            a,b=(r["basis_ladder"][-1]["energy_upper"] for r in rows if r["candidate"]==label)
            self.assertLess(abs(a-b),.003)
