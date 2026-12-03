"""High-density quadratic Bose-gas benchmark, NOT a bulk equation of state.

Equal species masses, uniform neutral mixture, rank-positive Coulomb Gram.
A continuum local-density extrapolation in free space is approximate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss

from .stage3_statistics import CASES
from .stage2_svm import couplings


def integrand(q):
    e = q*q/2
    return 1/(np.hypot(e, 1)+e)**2


def run():
    val,err = quad(integrand, 0, np.inf, epsabs=1e-12, epsrel=1e-12)
    x,w = leggauss(80)
    x,w=(x+1)/2,w/2
    check = np.dot(w,integrand(x/(1-x))/(1-x)**2)
    assert abs(check-val)<1e-11
    c=val/(4*np.pi**2)
    data=[]
    for case,eta in CASES:
        g = couplings(case,eta)
        assert np.linalg.norm(g@np.ones(3))<1e-12
        lam=np.linalg.eigvalsh(g)
        assert lam.min()>-1e-12
        lam=lam[lam>1e-10]
        coeff=float(c*np.sum((4*np.pi*lam/3)**1.25))
        # normalized Gaussian condensate density rho = N/(pi^1.5 L^3) exp(-r²/L²).
        ld=coeff*np.pi**(-3/8)*(4/5)**1.5
        a=.75
        L0=(8*a/(3*ld))**.8
        e0=a/L0**2-ld/L0**.75
        data.append(dict(candidate=case, eta=eta, gram=g.tolist(),
                         charge_modes=lam.tolist(),
                         bulk_quadratic_correlation_energy_per_particle_minus_c_times_rho_quarter=coeff,
                         gaussian_envelope_radius_coefficient_L_times_N_one_fifth=L0,
                         gaussian_envelope_energy_coefficient_E_over_N_seven_fifths=e0))
    return dict(method=__doc__.strip(),
                modal_dispersion='omega(k)^2 = k^4/4 + (4 pi rho / 3) lambda for each nonzero Gram eigenvalue lambda',
                correlation_energy_density='-C * rho^(5/4); uses only the quadratic Bogoliubov correction about a uniform condensate.',
                free_local_density_functional='3 N/(4 L^2) - A N^(5/4)/L^(3/4); minimizing formal Gaussian scale gives L ~ N^(-1/5), E ~ -N^(7/5).',
                validity='No rigorous extension of the equal/opposite unit-charge Dyson result is claimed. This calculation is neither an all-N variational proof nor a prediction of actual bulk pressure or saturation density. It does not apply to finite N clusters or to the relativistic regime.',
                checks={'quadrature_estimated_abs_error':err,'quadrature_independent_absolute_delta':float(abs(check-val))},
                candidates=data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('results/gauge_comparison/many_body/bosonic_high_density_model.json'))
    a=p.parse_args()
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n')
