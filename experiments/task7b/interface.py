"""Static Task 7B walls and conditional thin-wall nucleation estimates."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson, solve_bvp
from scipy.linalg import eig_banded
from scipy.optimize import brentq
from scipy.special import expit


HBARC_EV_M = 1.973269804e-7
EV_J = 1.602176634e-19


def _coef(xi):
    return (9 - 45 / (8 * xi)) / (2 * (1 - 0.75 / xi)) - 1.5


def _u(a, b, d):
    n = a*a + b*b
    return -n*n + 0.5*n**3 + (-2+d*n)*a*a*b*b


def _du(a, b, d):
    n = a*a + b*b
    h = -2*n + 1.5*n*n + d*a*a*b*b
    C = -2+d*n
    return 2*a*(h+C*b*b), 2*b*(h+C*a*a)


def _liquid(mu, c2, c3):
    disc = c2*c2 + 3*c3*mu
    if disc < 0:
        return 0., 0.
    n = (-c2+np.sqrt(disc))/(3*c3)
    return float(n), float(c2*n*n+c3*n**3-mu*n)


def _wall(left, right, mu, d, L, nx, reference, kind, k=1):
    x = np.linspace(-L/2, L/2, nx)
    w = expit(2*k*x)
    wprime = 2*k*w*(1-w)
    left, right = np.asarray(left), np.asarray(right)
    if kind == 'plus_minus':
        values = np.stack((left[0]*np.sqrt(1-w), right[1]*np.sqrt(w)))
        derivs = np.stack((-k*w*values[0], k*(1-w)*values[1]))
    else:
        values = left[:, None]*(1-w) + right[:, None]*w
        derivs = (right-left)[:, None]*wprime
    def rhs(x, y):
        a, b, va, vb = y
        da, db = _du(a,b,d)
        return np.stack((va,vb,da/2-mu*a,db/2-mu*b))
    def bc(yl, yr):
        return np.r_[yl[:2]-left, yr[:2]-right]
    sol = solve_bvp(rhs, bc, x, np.vstack((values, derivs)), tol=2e-7, max_nodes=16000)
    xp = np.linspace(x[0], x[-1], 4*nx-3)
    a,b,va,vb = sol.sol(xp)
    kinetic = va*va+vb*vb
    W = _u(a,b,d) - mu*(a*a+b*b) - reference
    sigma = float(simpson(kinetic+W,x=xp))
    f = a*a / np.maximum(a*a + b*b, 1e-50)
    y = (f-f[-1])/(f[0]-f[-1])
    x10 = np.interp(.1, y[::-1], xp[::-1])
    x90 = np.interp(.9, y[::-1], xp[::-1])
    residual = float(np.max(np.abs(kinetic-W)))
    return {'converged': bool(sol.success and residual < 2e-5),
            'sigma_scaled': sigma, 'width_10_90_scaled': float(x10-x90),
            'first_integral_abs_error': residual, 'box_length_scaled': L,
            'initial_mesh_points': nx, 'adaptive_mesh_points': int(sol.x.size),
            'center_density_scaled': float((a*a+b*b)[xp.size//2])}, (xp, a*a, b*b)


def _bounce(n, d, length_factor, nx):
    """Symmetric GP stationary saddle at a mixed far-field chemical potential."""
    cm = .5+d/4
    mu = -3*n+3*cm*n*n
    A = (2-d*n)*n
    fxx = (3+1.5*d)*n-3
    fxy = (3-.5*d)*n-1
    fyy = (3-.5*d)*n-3
    B = (fxy*fxy/fxx-fyy)/2
    k = np.sqrt(A)
    L = length_factor/k
    x = np.linspace(0,L,nx)
    p = np.sqrt(A/B)/np.cosh(k*x)
    pp = -k*p*np.tanh(k*x)
    core_s = np.sqrt(np.maximum(n-(fxy/fxx)*p*p,1e-8))
    core_sp = -(fxy/fxx)*p*pp/core_s
    def rhs(x,y):
        a,b,va,vb = y
        da,db = _du(a,b,d)
        return np.stack((va,vb,da/2-mu*a,db/2-mu*b))
    bg = np.sqrt(n/2)
    def bc(yl,yr):
        return np.r_[yl[2:],yr[:2]-bg]
    sol = solve_bvp(rhs,bc,x,np.stack((core_s+p,core_s-p,core_sp+pp,core_sp-pp))/np.sqrt(2),
                    tol=1e-8,max_nodes=12000)
    xp = np.linspace(0,L,4*nx-3)
    a,b,va,vb = sol.sol(xp)
    K = va*va+vb*vb
    W = _u(a,b,d)-mu*(a*a+b*b)-(-1.5*n*n+cm*n**3-mu*n)
    spin = a*a-b*b
    center = float(spin[0]/(a[0]**2+b[0]**2))
    halfwidth = float(np.interp(.5*spin[0],spin[::-1],xp[::-1]))
    err = float(np.max(np.abs(K-W)))
    # Dirichlet full-box Hessian in interleaved (a,b) ordering, excluding boundaries.
    vals = sol.sol(np.linspace(0,L,nx))[0:2, :-1]
    aa, bb = np.concatenate((vals[:, :0:-1], vals), axis=1)
    na, nb = aa*aa, bb*bb
    dens = na+nb
    h = -2*dens + 1.5*dens**2 + d*na*nb
    cc = -2+d*dens
    invh2 = ((nx-1)/L)**2
    diag = np.empty(2*aa.size)
    diag[0::2] = 2*invh2 + h+cc*nb + 2*na*(-2+3*dens+2*d*nb)-mu
    diag[1::2] = 2*invh2 + h+cc*na + 2*nb*(-2+3*dens+2*d*na)-mu
    band = np.zeros((3,diag.size))
    band[0] = diag
    band[1,0:-1:2] = 2*aa*bb*(-2+3*dens+d*dens+cc)
    band[2,:-2] = -invh2
    eig = eig_banded(band,lower=True,eigvals_only=True,select='i',select_range=(0,2))
    return {'converged':bool(sol.success and center > .01 and err < 2e-7 and eig[0] < 0
                              and abs(eig[1]) < .03*abs(eig[0]) and eig[2] > 0),
            'hessian_lowest_3_scaled':eig.tolist(),
            'barrier_1d_scaled':float(2*simpson(K+W,x=xp)),
            'spin_halfmax_radius_over_ell0':halfwidth,
            'first_integral_abs_error':err, 'center_spin_fraction':center,
            'half_box_length_scaled':float(L), 'initial_mesh_points':nx}


def _run_xi(xi):
    d = _coef(xi)
    nc = 2/d
    cm = (0.5+d/4)
    nm_sat = .75/cm
    mu_spin = -3*nc + 3*cm*nc**2
    mu_coex = brentq(lambda mu: _liquid(mu,-1,.5)[1]-_liquid(mu,-1.5,cm)[1],
                     -1.5**2/(3*cm), mu_spin)
    np_coex, omega_coex = _liquid(mu_coex,-1,.5)
    nm_coex, _ = _liquid(mu_coex,-1.5,cm)
    assert omega_coex > 0 and nm_coex < nm_sat < nc
    nucleation=[]
    for f in (.01,.1,.25,.5,.8,.95):
        n = nm_sat + f*(nc-nm_sat)
        mu = -3*n+3*cm*n*n
        npure, omin = _liquid(mu,-1,.5)
        gap = -1.5*n*n+cm*n**3-mu*n-omin
        coarse = _bounce(n,d,10,301)
        fine = _bounce(n,d,14,801)
        valid = coarse['converged'] and fine['converged']
        if valid:
            fine['coarse'] = coarse
            fine['barrier_refinement_relative'] = abs(fine['barrier_1d_scaled']/coarse['barrier_1d_scaled']-1)
            fine['radius_refinement_relative'] = abs(fine['spin_halfmax_radius_over_ell0']/coarse['spin_halfmax_radius_over_ell0']-1)
            assert fine['barrier_1d_scaled'] > 0 and fine['barrier_refinement_relative'] < 5e-4
            assert fine['radius_refinement_relative'] < 5e-3
        nucleation.append({'mixed_density_over_n_sat_NR': n, 'stable_pure_density_over_n_sat_NR': npure,
            'delta_omega_scaled': gap, 'one_dimensional_saddle':fine if valid else None})
    assert all(x['one_dimensional_saddle'] is not None for x in nucleation)
    rows, profiles = [], {}
    for n in (.68, .7, .85, 1., 1.2, 1.6):
        if n <= nc:
            continue
        k = np.sqrt(n*(-2+d*n))
        x = np.linspace(-12/k,12/k,2401)
        p = expit(-2*k*x)
        assert abs(simpson(2*(-2+d*n)*n*n*p*(1-p),x=x)/(n*k)-1) < 1e-8
        mu = -2*n+1.5*n*n
        ref = -n*n+.5*n**3-mu*n
        nm, mixed_omega = _liquid(mu,-1.5,cm)
        wmin = min(0,mixed_omega)-ref
        row = {'n_over_n_sat_NR': n, 'fixed_n_sigma_scaled': n*k,
               'fixed_n_width_10_90_scaled': float(np.log(9)/k),
               'pure_mu_scaled': mu, 'lowest_competing_bulk_gap_scaled': wmin,
               'density_relaxed': None}
        if wmin >= -1e-12:
            L = max(36,24/k)
            coarse,_ = _wall([np.sqrt(n),0],[0,np.sqrt(n)],mu,d,L,401,ref,'plus_minus',k)
            fine,pdata = _wall([np.sqrt(n),0],[0,np.sqrt(n)],mu,d,L*1.25,1001,ref,'plus_minus',k)
            fine['coarse'] = coarse
            fine['sigma_refinement_relative'] = abs(fine['sigma_scaled']/coarse['sigma_scaled']-1)
            fine['width_refinement_relative'] = abs(fine['width_10_90_scaled']/coarse['width_10_90_scaled']-1)
            assert fine['converged'] and coarse['converged'] and fine['sigma_refinement_relative'] < 5e-4
            assert fine['width_refinement_relative'] < 5e-3
            assert fine['sigma_scaled'] <= row['fixed_n_sigma_scaled']*(1+1e-5)
            if n == 1.:
                fine['two_NR_vacuum_walls_sigma_scaled'] = float(1/np.sqrt(2))
                assert fine['sigma_scaled'] < fine['two_NR_vacuum_walls_sigma_scaled']
            row['density_relaxed'] = fine
            profiles[n] = pdata
        else:
            row['density_relaxed_status'] = 'Pure ends do not minimize grand potential; cannot assign an equilibrium free wall.'
        rows.append(row)
    return {'xi': xi, 'n_crit_over_n_sat_NR': nc, 'n_mix_sat_over_n_sat_NR': nm_sat,
            'above_spinodal': {'activated_radius': None, 'barrier_scaled': 0.0,
                                'conditions': 'Uniform equal mixture; box must support an unstable wavelength.'},
            'coexistence': {'mu_scaled':mu_coex,'n_mixed_scaled':nm_coex,'n_pure_scaled':np_coex,
                           'equal_grand_potential_scaled':omega_coex,'vacuum_has_lower_grand_potential':True},
            'walls': rows, 'nucleation': nucleation,
            'nucleation_interpretation': {
                'fixed_density': 'Mixing energy is linear in n_plus*n_minus; the crossing and composition spinodal coincide. No metastable fixed-density composition window.',
                'density_relaxed': 'In the compressed metastable mixed branch, pure liquid is favored at a different density at the same chemical potential. Above spinodal there is no activated barrier for permitted unstable wavelengths.',
                'radius_and_limits': '1D stationary reservoir saddle with spin half-maximum radius, not a capillary radius or a nucleation rate. A conserved finite periodic box requires a compensating composition shift outside the nucleus. Pure/mixed formal coexistence is above vacuum in grand potential, so no valid 2D/3D thin-wall estimate is inferred from it.',
            }}, profiles


def run(root):
    """Return JSON-safe dict; write interface.png in task 7B figures."""
    root = Path(root)
    summary = json.loads((root/'results/task7a/summary.json').read_text())
    with (root/'results/task1/representative_sets.csv').open(newline='') as handle:
        task1 = {r['name']:r for r in csv.DictReader(handle)}
    rows, profiles = {}, {}
    for xi in (10,100):
        rows[str(xi)], profiles[xi] = _run_xi(xi)
    sets = {}
    for label, s in summary['sets'].items():
        nr = s['xi'] > .75
        if not nr:
            sets[label] = {'status':s['status'],'NR_valid':False,
                           'reason':'b_eff < 0; GP saturation and wall inapplicable'}
            continue
        mass, a = s['M'], s['lam4']/(8*s['M']**2)
        b = s['c6']/(24*mass**3)*(1-.75/s['xi'])
        ns = a/(2*b)
        mu0 = a*ns
        length = 1/np.sqrt(2*mass*mu0)
        sigma0 = mu0*ns*length*EV_J/HBARC_EV_M**2
        ref = float(task1[s['name']]['sigma_surf_J_m2']) if s['name'] in task1 else None
        at_sat = next(row for row in rows['100']['walls'] if row['n_over_n_sat_NR']==1.)
        sets[label] = {'status':s['status'],'NR_valid': True,
                       'ell0_m': float(length*HBARC_EV_M), 'sigma_unit_J_m2': float(sigma0),
                       'sigma_plus_vacuum_NR_J_m2': float(sigma0/(2*np.sqrt(2))),
                       'sigma_plus_vacuum_task1_J_m2': ref,
                       'sigma_plus_minus_relaxed_at_n_sat_J_m2': float(sigma0*at_sat['density_relaxed']['sigma_scaled']),
                       'sigma_ratio_to_task1': (float(sigma0*at_sat['density_relaxed']['sigma_scaled']/ref) if ref else None),
                       'width_10_90_relaxed_at_n_sat_m': float(length*HBARC_EV_M*at_sat['density_relaxed']['width_10_90_scaled'])}
    assert sets['E']['status'] == 'preliminary_unadopted'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig_dir = root/'results/figures/task7b'
    fig_dir.mkdir(parents=True,exist_ok=True)
    fig,ax = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    x, p, m = profiles[100][1.]
    xlim=10
    ax[0].plot(x,p,label='Plus')
    ax[0].plot(x,m,label='Minus')
    ax[0].plot(x,p+m,'--',label='Total')
    ax[0].set(xlim=(-xlim,xlim),xlabel='x / ell0',ylabel='n / n_sat_NR',title='Relaxed wall at xi = 100')
    ax[0].legend()
    cases=rows['100']['walls']
    ax[1].plot([r['n_over_n_sat_NR'] for r in cases],[r['fixed_n_sigma_scaled'] for r in cases],'o-',label='Fixed density')
    relaxed=[r for r in cases if r['density_relaxed']]
    ax[1].plot([r['n_over_n_sat_NR'] for r in relaxed],[r['density_relaxed']['sigma_scaled'] for r in relaxed],'o-',label='Relaxed density')
    task1_scaled=sets['A']['sigma_plus_vacuum_task1_J_m2']/sets['A']['sigma_unit_J_m2']
    ax[1].axhline(task1_scaled, color='k',linestyle='--',label='Task 1 plus-vacuum')
    ax[1].set(xlabel='Bulk n / n_sat_NR',ylabel='Scaled surface tension',title='Wall tension comparison')
    ax[1].legend()
    fig.savefig(fig_dir/'interface.png', dpi=160)
    plt.close(fig)
    return {'normalization': {'density':'n_s = a/(2 b_eff)', 'energy_per_particle':'mu0 = a*n_s',
           'length':'ell0 = (2 M mu0)^(-1/2)', 'tension':'mu0*n_s*ell0',
           'barrier_d_dimensional':'multiply scaled barrier by mu0*n_s*ell0^d'},
            'by_xi':rows,'by_set':sets,'figure':'results/figures/task7b/interface.png'}
