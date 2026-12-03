"""Stage VII spherical Yukawa and charge/partition acceptance checks."""
from pathlib import Path
import json
import unittest

import numpy as np
from scipy.integrate import quad

from experiments.gauge_comparison.stage7_mixed_collective import (
    MAT, center_shape, moment_shape, yukawa_shape, charge
)

ROOT=Path(__file__).resolve().parents[1]


class MixedCollectiveTests(unittest.TestCase):
    def test_uniform_sphere_center_and_bargmann_moment(self):
        for R in (.009,.8,4.,60.):
            got=yukawa_shape(0.,R,1.)
            exact,_=quad(lambda s:s*np.exp(-s),0.,R)
            self.assertAlmostEqual(got,exact,places=13)
            expect=moment_shape(R)
            integral=quad(lambda s:s*yukawa_shape(s,R,1.),0.,R,epsabs=1e-13)[0]
            integral+=quad(lambda s:s*yukawa_shape(s,R,1.),R,np.inf,epsabs=1e-13)[0]
            self.assertAlmostEqual(expect,integral,delta=1e-9*max(expect,1e-8))
            self.assertAlmostEqual(yukawa_shape(R-1e-8,R,1.),
                                   yukawa_shape(R+1e-8,R,1.),places=7)

    def test_small_radius_coulomb_and_saturated_large_radius(self):
        x=1e-5
        self.assertLess(abs(center_shape(x)/(x*x/2)-1),1e-5)
        self.assertLess(abs(yukawa_shape(x/2.,x,1.)/(x*x*(.5-.25/6))-1),1e-5)
        self.assertAlmostEqual(center_shape(70.),1.,places=14)
        self.assertEqual(charge('pAeBC'),[0,0,0])
        self.assertEqual(charge('peA'),[0,2,0])

    def test_artifacts_distinguish_wavefunction_binding_from_thermal_retention(self):
        data=json.loads((ROOT/MAT/'collective_trapping.json').read_text())
        self.assertEqual(data['strict_witness_count'],5)
        self.assertEqual(data['wide_proxy_count'],166)
        for r in data['cases']:
            c=r['critical_size']
            self.assertLess(c['r_below_which_no_s_state_Bargmann_m'],c['r_first_zero_slope_m'])
            self.assertLess(c['r_first_zero_slope_m'],c['r_above_which_s_state_certified_sine_Ritz_m'])
            sample=r['fixed_sphere_samples'][1]
            self.assertAlmostEqual(sample['host_mass_kg'],1.)
            self.assertLess(sample['independent_box_eigenvalue_controls'][-1]['energy_eV'],0.)
            self.assertLess(sample['max_log_equilibrium_enrichment_at_fixed_chemical_potential']['300.0'],1e-9)

    def test_counting_is_conditional_and_growth_energetic_identification(self):
        s=json.loads((ROOT/MAT/'storage_capacity.json').read_text())
        self.assertEqual(len(s['cases']),5)
        for r in s['cases']:
            self.assertFalse(r['one_site_assumption_used'])
            self.assertFalse(r['MB_valid_at_target'])
            self.assertLess(r['ratio_conditional_fermion_orbital_mass_upper_to_target'],1e-12)
        x=json.loads((ROOT/MAT/'neutral_growth_channels.json').read_text())
        for r in x['cases']:
            for p in r['energetic_growth_channels']:
                self.assertEqual(p['total_bare_gauge_charge'],[0,0,0])
                self.assertGreater(p['lower_bound_on_exothermicity_to_separated_ordinary_mana_eV'],13.5)

if __name__=='__main__':
    unittest.main()
