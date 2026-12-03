import unittest
from dataclasses import replace
import numpy as np
from experiments.gauge_comparison.stage5_chain import Config, evolve, profiles, green, free_checks


SPECTRUM={'energies':[-4.,-3.,-2.5],
          'gauge_z_dipole_matrices': [[[0.,1.,0.],[1.,0.,0.],[0.,0.,0.]],
                                     [[0.,0.,1.],[0.,0.,0.],[1.,0.,0.]]],
          'scalar_source_matrices': [np.diag([2.,3.,1.]),np.diag([3.,1.,2.])]}


class Chain(unittest.TestCase):
    def test_static_green_and_retardation(self):
        for mass in (0.,.18,.5):
            for R in (0.,4.,9.):
                cfg=Config(modes=120,scalar_mass=mass,separation=R)
                w,a,b=profiles(cfg)
                self.assertAlmostEqual((a/w**2)@b,green(R,mass,np.hypot(cfg.width_m,cfg.width_o)),places=11)
        assert free_checks()[-1]['max_abs_massless_step_error']<3e-10

    def test_conservative_pulse_and_decoupling(self):
        cfg=Config(modes=64,kmax=9.,duration=18.,idle=20.,tail=10.)
        f=evolve(SPECTRUM,0,cfg,save_trace=False)
        self.assertGreater(f['held_mana_target_population'],.95)
        self.assertGreater(abs(f['hold_minus_initial']['clock_near_over_far']),1e-6)
        self.assertLess(f['max_energy_work_residual'],1e-5)
        z=evolve(SPECTRUM,0,replace(cfg,mana_wilson=0.),save_trace=False)
        self.assertLess(abs(z['hold_minus_initial']['clock_near_over_far']),1e-11)
        self.assertGreater(z['held_mana_target_population'],.95)

    def test_carrier_tracks_state_label_not_sorted_energy(self):
        perm=[0,2,1]
        rev=dict(energies=np.asarray(SPECTRUM['energies'])[perm],
                 gauge_z_dipole_matrices=np.asarray(SPECTRUM['gauge_z_dipole_matrices'])[[1,0]][:,perm,:][:,:,perm],
                 scalar_source_matrices=np.asarray(SPECTRUM['scalar_source_matrices'])[:,perm,:][:,:,perm])
        r=evolve(rev,0,Config(modes=36,duration=18.,idle=12.,tail=10.),save_trace=False)
        self.assertGreater(r['held_mana_target_population'],.95)
        self.assertAlmostEqual(r['carrier'],1.5,places=2)

    def test_dressed_initial_no_pulse(self):
        r=evolve(SPECTRUM,0,Config(modes=36,duration=12.,idle=10.,tail=10.,drive=False),save_trace=False)
        self.assertLess(abs(r['hold_minus_initial']['phi_ordinary']),1e-12)
        self.assertLess(r['max_energy_work_residual'],1e-10)


if __name__=='__main__':
    unittest.main()
