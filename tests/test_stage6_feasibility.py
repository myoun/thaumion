import unittest
import numpy as np
from scipy.integrate import quad

from experiments.gauge_comparison.stage6_feasibility import (
    ALPHA, HC, ME, W, center_phi, geometry, ordinary_slopes, outside_factor,
    scan_row, shell_acc, state_inputs, tail_screen, u_center, units,
)


class FeasibilityTests(unittest.TestCase):
    def test_center_radial_integral(self):
        for x in [1e-7, 1e-4, .01, .5, 8., 700.]:
            integ = quad(lambda z: z*np.exp(-z),0,x)[0]
            self.assertAlmostEqual(float(u_center(np.array(x)))/integ, 1., places=8)

    def test_finite_sphere_independent_angle_integral(self):
        for x,y in [(.002,.004),(.12,.24),(2.,3.),(9.,11.)]:
            # radial shell, averaged exp(-distance)/distance over polar cosine
            def integrand(t):
                def angular(cos):
                    d=np.sqrt((y-t)**2+2*y*t*(1-cos))
                    return np.exp(-d)/d
                return t*t*quad(angular,-1,1,epsabs=2e-13)[0]/2
            measured=quad(integrand,0,x,epsabs=2e-17)[0]*3*y/x**3
            self.assertAlmostEqual(outside_factor(x,y)/measured,1.,places=8)

    def test_force_gradient_and_overflow(self):
        rn,r=geometry(1.,1000.,.01)
        m=np.array([1.e-6,3.e-6])
        ds=W*np.array([.4,.1]); dt=W*np.array([.2,.3])
        from experiments.gauge_comparison.stage6_feasibility import EV_KG,C
        potential=lambda x:-HC/(4*np.pi*x*EV_KG)*np.sum(ds*dt*outside_factor(m*rn/HC,m*x/HC))
        step=1e-6
        fd=C**2*(potential(r+step)-potential(r-step))/(2*step)
        self.assertAlmostEqual(shell_acc(m,1.,rn,r,ds,dt)/fd,1.,places=7)
        self.assertTrue(np.isfinite(outside_factor(1e5,1e5+1)))
        phi=center_phi(m,1000.,rn,ds)
        self.assertTrue(np.all(phi<0))

    def test_sufficiency_is_for_scalar_only(self):
        self.assertAlmostEqual(tail_screen(np.array([.2]),np.array([.1]),1.,
                                         np.array([.1]),2.), .1/(2*np.pi))
        self.assertIsNone(tail_screen(np.array([.2]),np.array([-.1]),1.,
                                     np.array([.1]),2.))

    def test_scalings_and_nominal_point(self):
        e,a,t=units(ME,ALPHA)
        e2,a2,t2=units(ME,2*ALPHA)
        self.assertAlmostEqual(e2/e,4.)
        self.assertAlmostEqual(a2/a,.5)
        self.assertAlmostEqual(t2/t,.25)
        m,dh=ordinary_slopes()
        self.assertTrue(9e8<m<1e9)
        self.assertTrue(np.all(dh>0))
        r=scan_row(ME,ALPHA,1e-6,1.,1.,.01,*state_inputs(),record_detail=True)
        self.assertGreater(r['range_m'][0]/r['a0_m'],1e8)
        self.assertTrue(r['classification_flags']['partial_E1_survival_99pct_during_pulse'])
        self.assertFalse(r['classification_flags']['ordinary_bulk_scalar_energy_lt_0p01eV_per_atom'])
        self.assertLess(r['scalar_only_point_yukawa_Bargmann_upper_for_s_count'],1.)

if __name__=='__main__':
    unittest.main()
