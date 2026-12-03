"""Checks of the audited pure-ABC exterior and pressure/instability diagnostics."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.gauge_comparison import stage7_pure as s


class PureManaChecks(unittest.TestCase):
    def test_casimir_polder_dipole_single_pole_limits(self):
        e=np.array([.7]); d=np.array([[1.2]])
        c6=3*d[0,0]**4/e[0]
        low=s.cp_effective_c6(e,d,0.)
        assert_allclose(low,c6,rtol=1e-10)
        r=1e6
        static=2*d[0,0]**2/e[0]
        hi=s.cp_effective_c6(e,d,r)
        c7=23*static**2/(4*np.pi*s.ALPHA)
        assert_allclose(hi*r,c7,rtol=1e-6)

    def test_tail_bessel_matches_integration_for_unknown_cores(self):
        for theta in (0.,.8,1.4,1.8):
            a=s.exact_tail(8.348,1.5,8.,theta)
            b=s.outward_tail(8.348,1.5,8.,theta)
            assert_allclose(a,b,rtol=1e-8,atol=1e-8)
        self.assertGreater(s.exact_tail(8.348,1.5,8.,0.),0)
        self.assertLess(s.exact_tail(8.348,1.5,8.,1.4),0)

    def test_retarded_fluid_dispersion_independent_full_eigensystem(self):
        q=np.array([.42,.30]);m=np.array([1.,2.])
        n,M,k=3.,2.,.6
        slope=.08
        g,gs,err=s.fluid_growth(k,n,M,q,m,slope,True)
        D=np.diag(np.r_[k*k/M*(slope+k*k/(4*M)),k*k+m*m])
        D[0,1:]=D[1:,0]=k*q*np.sqrt(n/M)
        eig=np.linalg.eigvalsh(D)
        self.assertLess(eig[0],0)
        assert_allclose(g*g,-eig[0],rtol=1e-10)
        self.assertLess(g,gs)
        self.assertLess(err,1e-10)
        self.assertEqual(s.fluid_growth(k,n,M,q,m,2*s.Aphi(k,q,m)*n,True)[0],0.)
        T=(s.Aphi(k,q,m)*n/3)/s.KB
        self.assertGreater(s.collisionless_growth(k,n,M,q,m,T),0)
        self.assertEqual(s.collisionless_growth(k,n,M,q,m,4*T),0)

    def test_finite_box_pressure_and_quantum_wavenumber_cutoff(self):
        q=np.array([.10]);m=np.array([1.]); n=M=1.
        small=s.discrete_box(n,M,q,m,0.,True,2*np.pi*s.HC/.4,2.)
        large=s.discrete_box(n,M,q,m,0.,True,2*np.pi*s.HC/.1,2.)
        warm=s.discrete_box(n,M,q,m,.02,False,2*np.pi*s.HC/.1,2.)
        self.assertFalse(small['fluid_unstable_mode_found'])
        self.assertTrue(large['fluid_unstable_mode_found'])
        self.assertFalse(warm['fluid_unstable_mode_found'])
        self.assertTrue(s._possible_shell(3))
        self.assertFalse(s._possible_shell(7))
        self.assertFalse(s._possible_shell(28))

    def test_eos_roots_and_exact_raw_screen(self):
        rows,info=s.witnesses(s.ROOT)
        self.assertEqual(len(rows),5)
        self.assertEqual(info['strict_count'],10)
        self.assertEqual(info['raw_count'],14400)
        A=.021;M=7.
        ncl=2*s.KB*300/A
        nfe=((2./5/M)*(6*np.pi*np.pi/2)**(2/3)/A)**3
        for kind,n,t in (('classical',ncl,300),('ideal_degenerate_fermion',nfe,0)):
            q=s.mean_field_p(n,M,A,kind,T=t)
            self.assertLess(abs(q['total_partial_pressure_Pa']/q['kinetic_pressure_Pa']),1e-12)
            self.assertLess(q['bulk_modulus_Pa'],0)

    def test_archived_boundary_not_eos(self):
        p=s.ROOT/s.OUT/'stability_analysis.json'
        if not p.is_file():
            self.skipTest('Generate pure-mana artifacts first')
        rows=json.loads(p.read_text())['zero_pressure_analysis']
        for a in rows:
            self.assertTrue(a['physical_eos_unverified'])
            for k in ('classical_at_P0','fermi_at_P0'):
                r=a[k]
                self.assertLess(abs(r['total_partial_pressure_Pa']/r['kinetic_pressure_Pa']),1e-11)
                self.assertLess(r['bulk_modulus_Pa'],0)


if __name__=='__main__':
    unittest.main()
