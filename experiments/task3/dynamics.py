"""Self-consistent radial fields and dynamical portal diagnostics."""

import math

import numpy as np
from scipy.integrate import cumulative_trapezoid, quad, solve_bvp, solve_ivp
from scipy.special import expit, spherical_jn

from .cavity import MASS_PHI_EV, interface, leakage


def radial_bvp(params, radius, thickness, state, points, tolerance):
    """Time-averaged harmonic fields with fixed charge and scalar action.

    Coordinates are x=m_phi*r, v=x*f/sqrt(rho_sat), u=x*a/a_scale.
    The outer Dirichlet boundary is a numerical reflector.
    """
    m = MASS_PHI_EV
    rho = params.rho_sat_ev2
    barrier = params.kappa*rho
    k, q, omega, _, _ = leakage(radius, thickness, barrier)
    inner, outer = m*radius, m*(radius+thickness)
    end = outer + min(4*m/q, inner/2)
    x = np.linspace(0, end, points)
    wall_length = interface(params)[0]*m
    scale = math.sqrt(state['action']*m**3/(2*np.pi*omega*inner))
    charge_target = state['charge']*m**3/(8*np.pi*rho)
    action_target = state['action']*m**3/(2*np.pi*scale**2)
    mass_sq = params.mass_ev**2
    binding = params.lam4_phys*rho/4

    def fields(xx, yy):
        v, dv, u, du = yy[:4]
        f = np.divide(v, xx, out=dv.copy(), where=xx != 0)
        a = np.divide(u, xx, out=du.copy(), where=xx != 0)
        return f, a

    def ode(xx, yy, par):
        v, dv, u, du = yy[:4]
        f, a = fields(xx, yy)
        psi_potential = (binding*par[0] - params.lam4_phys*rho*f*f
                         + params.c6_ev_m2*rho**2*f**4 + params.kappa*scale**2*a*a/4)/m**2
        phi_potential = barrier/m**2*(f*f-par[1])
        return np.array([dv, psi_potential*v, du, phi_potential*u, v*v, u*u])

    def boundary(left, right, par):
        mu = math.sqrt(max(mass_sq-binding*par[0], mass_sq*.01))
        rate = math.sqrt(max(m*m+barrier*par[1], m*m*.01))
        return np.array([left[0], left[2], right[0], right[2], left[4], left[5],
                         right[4]*mu/charge_target-1, right[5]*rate/action_target-1])

    v = x*np.sqrt(expit(2*(x-inner)/wall_length)*expit(2*(outer-x)/wall_length))
    u = np.where(x <= inner, np.sin(k*x/m),
                 np.sin(k*radius)*np.exp(-q*np.maximum(0, x-inner)/m))
    y = np.array([v, np.gradient(v, x), u, np.gradient(u, x),
                  cumulative_trapezoid(v*v, x, initial=0), cumulative_trapezoid(u*u, x, initial=0)])
    solved = solve_bvp(ode, boundary, x, y, [(mass_sq-state['chemical_ev']**2)/binding,
                                           k*k/barrier], tol=tolerance, max_nodes=16000)
    metrics = {'converged': bool(solved.success), 'message': solved.message,
               'nodes': int(solved.x.size), 'rms_residual': float(np.max(solved.rms_residuals)),
               'boundary_residual': float(np.max(np.abs(boundary(solved.y[:, 0], solved.y[:, -1], solved.p))))}
    x = np.linspace(0, end, 2001)
    f, a = fields(x, solved.sol(x))
    metrics.update({'omega_ev': math.sqrt(max(0., m*m+barrier*solved.p[1])),
                    'mu_ev': math.sqrt(max(0., mass_sq-binding*solved.p[0])),
                    'peak_density_over_cutoff': float(np.max(f*f))*rho/params.lambda_cutoff_ev**2,
                    'central_density_over_sat': float(f[0]**2),
                    'field_scale_ev': scale})
    return metrics, x, f, a, solved.sol


def smooth_wall_leakage(params, metrics, radius, end, profile, tolerance=2e-10):
    """Outgoing width from the flux of a narrow l=0 mode on the BVP density."""
    from scipy.optimize import brentq

    m = MASS_PHI_EV
    barrier = params.kappa*params.rho_sat_ev2/m**2
    meet = .65*m*radius
    guess = (metrics['omega_ev']/m-1)*(metrics['omega_ev']/m+1)

    def integrate(kinetic, dense=False):
        def rhs(x, y):
            potential = barrier*(profile(x)[0]/x)**2 if x else barrier*profile(0)[1]**2
            return np.array([y[1], (potential-kinetic)*y[0]])

        inner = solve_ivp(rhs, (0, meet), [0., 1.], rtol=tolerance,
                          atol=tolerance*.01, dense_output=dense)
        outer = solve_ivp(rhs, (end, meet), [1.+0j, 1j*math.sqrt(kinetic)], rtol=tolerance,
                          atol=tolerance*.01, dense_output=dense)
        if not (inner.success and outer.success):
            raise RuntimeError('Smooth-wall scattering integration failed')
        return inner, outer

    def residual(kinetic):
        inner, outer = integrate(kinetic)
        left, right = inner.y[:, -1], outer.y[:, -1]
        return left[1]/left[0] - (right[1]/right[0]).real

    kinetic = brentq(residual, .9*guess, 1.1*guess, xtol=5e-15)
    inner, outer = integrate(kinetic, dense=True)
    amplitude = inner.y[0, -1]/outer.y[0, -1]
    inside = quad(lambda x: abs(inner.sol(x)[0])**2, 0., meet)[0]
    outside = abs(amplitude)**2*quad(lambda x: abs(outer.sol(x)[0])**2, meet, end, limit=120)[0]
    rate = m*math.sqrt(kinetic/(1+kinetic))*abs(amplitude)**2/(inside+outside)
    return {'omega_ev': m*math.sqrt(1+kinetic), 'width_ev': rate,
            'phase_match_residual': abs(residual(kinetic))}


def radial_evolution(params, metrics, end, profile, cells, courant, duration):
    """Centered radial Klein-Gordon semi-discretization with leapfrog.

    Returns the discrete Noether invariant, energy errors, and field histories.
    Time and length use inverse m_phi. Fixed endpoints give zero boundary flux.
    """
    m = MASS_PHI_EV
    dx = end/cells
    steps = math.ceil(duration/(courant*dx))
    dt = duration/steps
    x = np.arange(1, cells)*dx
    init = profile(x)
    a_scale = metrics['field_scale_ev']
    psi_scale = math.sqrt(params.rho_sat_ev2)
    v = psi_scale*init[0].astype(complex)
    u = a_scale*init[2]
    w = -1j*metrics['mu_ev']/m*v
    z = np.zeros_like(u)
    mass = params.mass_ev/m
    quartic = params.lam4_phys/m**2
    sextic = params.c6_ev_m2/m**2
    coupling = params.kappa/m**2

    def lap(field):
        padded = np.pad(field, 1)
        return (padded[2:]+padded[:-2]-2*field)/dx**2

    def acceleration():
        density = abs(v/x)**2
        phi = u/x
        return (lap(v) - (mass**2-quartic*density+sextic*density**2+coupling*phi**2/2)*v,
                lap(u) - (1+coupling*density)*u)

    def invariants():
        density = abs(v/x)**2
        grad_v = np.diff(np.pad(v, 1))/dx
        grad_u = np.diff(np.pad(u, 1))/dx
        charge = -2*np.sum(np.imag(v.conj()*w))*dx
        scalar = (np.sum(z*z+(1+coupling*density)*u*u)+np.sum(grad_u**2))*dx/2
        energy = scalar + dx*(np.sum(abs(w)**2+abs(v)**2*(mass**2-quartic*density/2
                                                         +sextic*density**2/3)) + np.sum(abs(grad_v)**2))
        return charge, energy, scalar

    charge0, energy0, scalar0 = invariants()
    drift_q = drift_e = 0.0
    records = [(0., 0., 0., 1.)]
    acc_v, acc_u = acceleration()
    for i in range(1, steps+1):
        w += .5*dt*acc_v
        z += .5*dt*acc_u
        v += dt*w
        u += dt*z
        acc_v, acc_u = acceleration()
        w += .5*dt*acc_v
        z += .5*dt*acc_u
        charge, energy, scalar = invariants()
        dq, de = charge/charge0-1, energy/energy0-1
        drift_q = max(drift_q, abs(dq))
        drift_e = max(drift_e, abs(de))
        if i % max(1, steps//100) == 0 or i == steps:
            records.append((i*dt, dq, de, scalar/scalar0))
    return {'cells': cells, 'dt': dt, 'charge_error': drift_q, 'energy_error': drift_e,
            'scalar_energy_ratio': records[-1][-1]}, records


def floquet(pump, scalar_rate, modulation, damping):
    """Largest amplitude exponent for y''+2 gamma y'+(w^2+h cos(O t)) y=0."""
    period = 2*np.pi/pump

    def rhs(t, state):
        matrix = np.array([[0, 1], [-scalar_rate**2-modulation*np.cos(pump*t), -2*damping]])
        return (matrix@state.reshape(2, 2)).ravel()

    result = solve_ivp(rhs, (0, period), np.eye(2).ravel(), rtol=2e-10, atol=2e-12)
    return math.log(max(abs(np.linalg.eigvals(result.y[:, -1].reshape(2, 2)))))/period


def difference_drive(drive_rate, mode_rate=1., force=.001, damping=.02):
    """Fit absorbed power in the forced breathing-mode steady state (unit inertia)."""
    period = 2*np.pi/drive_rate

    def rhs(t, state):
        position, velocity = state
        return [velocity, force*np.cos(drive_rate*t)-2*damping*velocity-mode_rate**2*position]

    start = 12/damping
    sample = np.linspace(start, start+8*period, 501)
    result = solve_ivp(rhs, (0, sample[-1]), [0., 0.], t_eval=sample, rtol=2e-9, atol=1e-12)
    numeric = 2*damping*np.trapezoid(result.y[1]**2, sample)/(sample[-1]-start)
    analytic = damping*(force*drive_rate)**2/((mode_rate**2-drive_rate**2)**2+(2*damping*drive_rate)**2)
    return float(numeric), analytic


def pair_rate(params, radius, omega, distorted=False, nodes=70):
    """Golden Rule width in eV for a pressure-release acoustic breathing quantum.

    With distorted=True, retain the s-wave continuum of a uniform static droplet.
    With distorted=False, keep all vacuum partial waves via the density form factor.
    """
    from .cavity import eos

    m = MASS_PHI_EV
    if omega <= 2*m:
        return 0.0
    rho = params.rho_sat_ev2
    sat = eos(params, rho)
    cs2 = float(sat['cs2'])
    inertia = 2*np.pi*float(sat['u_rel']+sat['pressure'])*radius**5
    radial_nodes, radial_weights = np.polynomial.legendre.leggauss(nodes)
    angle = radial_nodes
    fraction = (radial_nodes+1)/2
    weights = radial_weights/2
    source = np.pi**2*(1-cs2)*weights*fraction**2*np.sinc(fraction)
    barrier = params.kappa*rho

    def radial_wave(p):
        square = (p*p-barrier)*radius**2
        if square >= 0:
            z = math.sqrt(square)
            value = np.sinc(z/np.pi)
            slope = math.cos(z)
            form = np.sinc(z*fraction/np.pi)
        else:
            z = math.sqrt(-square)
            value = -math.expm1(-2*z)/(2*z)
            slope = (1+math.exp(-2*z))/2
            form = np.exp(z*(fraction-1)) * (-np.expm1(-2*z*fraction))/(2*z*fraction)
        norm = math.hypot(p*radius*value, slope)
        return value/norm, form/norm

    def integrand(energy):
        p = math.sqrt(max(0, (energy-m)*(energy+m)))
        other = omega-energy
        q = math.sqrt(max(0, (other-m)*(other+m)))
        if distorted:
            first, fr = radial_wave(p)
            second, sr = radial_wave(q)
            scaled = 2*(first*second-np.dot(source, fr*sr))**2
        else:
            momentum = radius*np.sqrt((p-q)**2+2*p*q*(1+angle))
            profile = spherical_jn(0, momentum)
            near_root = abs(momentum-np.pi) < .5
            bulk = np.divide(profile, np.pi**2-momentum**2, out=np.zeros_like(momentum), where=~near_root)
            z = momentum[near_root]
            bulk[near_root] = np.sinc((z-np.pi)/np.pi)/(z*(z+np.pi))
            scaled = np.dot(radial_weights, (profile-np.pi**2*(1-cs2)*bulk)**2)
        return p*q*scaled

    # Scale the integration interval to avoid an absolute eV tolerance near threshold.
    span = omega-2*m
    integral = span*quad(lambda x: integrand(m+span*x), 0., 1., epsabs=0., epsrel=2e-8)[0]
    form_scale = 4*np.pi*rho*radius**3
    return params.kappa**2*form_scale**2*integral/(64*np.pi**3*inertia*omega)
