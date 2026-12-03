import unittest
import numpy as np

from experiments.gauge_comparison.stage7_environment import (
    BODIES, accumulation, archived, average_capture, beta_loss, cooling, drag, escape_surface,
    focus_area, maxwell_tail, single_capture, sigma_eV2,
)


class EnvTests(unittest.TestCase):
    def test_replay_all_unique(self):
        pts=archived()
        self.assertEqual(len(pts),6)
        self.assertTrue(all(p['site_overfill_ratio']>1 for p in pts[1:]))
        self.assertAlmostEqual(min(p['site_overfill_ratio'] for p in pts[1:]),24.48122112598888)
        self.assertAlmostEqual(pts[1]['zero_background_1kg_required_mass_kg'],.039959182071243285)

    def test_single_yukawa_closed_antiderivative(self):
        m=.00023; mu=1e6; v=.002; g=9.e-15
        A=2*(mu*v)**2
        for x1,x2 in [(0.,2.),(.1,2.),(1e-15,1e-10)]:
            truth=8*np.pi*mu**2*g*g*(x2-x1)/((m*m+A*x1)*(m*m+A*x2))
            self.assertAlmostEqual(sigma_eV2(np.array([g]),np.array([m]),mu,v,x1,x2)/truth,1.,places=9)

    def test_focus_is_not_capture(self):
        b=BODIES['Earth_like']
        self.assertGreater(focus_area(100.,escape_surface(b['M'],b['radius']),b['radius']),np.pi*b['radius']**2)
        s=single_capture(archived()[1],b,1e3)
        self.assertGreater(s['geometric_focused_interception_m3_s'],1)
        self.assertEqual(s['single_scatter_capture_cross_section_m2_scalar_only'],0.)
        self.assertGreater(single_capture(archived()[1],b,30.)['single_scatter_capture_cross_section_m2_scalar_only'],0.)
        self.assertAlmostEqual(beta_loss(5,5),1.)

    def test_conditional_source_and_loss(self):
        self.assertAlmostEqual(accumulation(2,0,5),10.)
        self.assertAlmostEqual(accumulation(2,.2,1000),10.)
        self.assertGreater(maxwell_tail(.1),maxwell_tail(10.))
        d=archived()[1]
        a=cooling(d,1e3,1.)['cooling_time_s_if_LTE_if_Q_from_thermal_bath']
        b=cooling(d,1e3,.1)['cooling_time_s_if_LTE_if_Q_from_thermal_bath']
        self.assertAlmostEqual(b/a,10.)

    def test_dilute_transport_and_transfer(self):
        g=np.array([1.1e-8]); m=np.array([.01])
        expected=sigma_eV2(g,m,100.,0.)
        self.assertAlmostEqual(sigma_eV2(g,m,100.,0.,transfer=True)/expected,1.,places=10)
        row=archived()[1]
        a=drag(row,300.,1e5)
        b=drag(row,300.,1e6)
        self.assertAlmostEqual(a['conditional_stopping_time_s']/b['conditional_stopping_time_s'],10.)
        self.assertTrue(b['dilute_range_screen_lt_point1'])

    def test_speed_cut_is_consequential(self):
        a=archived()[1]
        b=BODIES['Earth_like']
        z=average_capture(a,b,1000.,.01)
        self.assertGreater(z,average_capture(a,b,1000.,30.))
        self.assertGreater(z,0.)
        self.assertEqual(average_capture(a,b,1000.,100.),0.)


if __name__=='__main__':
    unittest.main()
