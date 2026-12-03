"""Complex Klein--Gordon screening at phi=0. Full nonlinear PDE, no NR truncation.

Use x'=Mx and t'=Mt; u=psi sqrt(c6/lambda4), q'=q c6/(M lambda4).
The relativistic momentum variable v=u_t is advanced symplectically.
"""
from functools import lru_cache
import math

import numpy as np
from scipy.fft import fftn, ifftn, fftfreq, next_fast_len
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss
from scipy.ndimage import label


_XG, _WG = leggauss(96)
DENS = (.5, .6, .7, .85, 1., 1.2)
DROP_DENS = (.6, .8, 1., 1.3, 1.6)
RADII = (5., 15., 40.)
XI = (100., 10., .5)


def pure_sat(xi):
    return 1.5 * math.sqrt(1 - 3 / (16 * xi))


def ell0(xi):
    return 4 * math.sqrt(xi / 3)


def potential(rho, xi):
    return rho + (-rho**2 / 2 + rho**3 / 3) / xi


def oscillator_action(a, q, xi):
    """Exact homogeneous total action 2 J_r + |q| at outer turning point u=a."""
    q = abs(q)
    e = potential(a*a, xi) + q*q / (4*a*a)
    fun = lambda r: e - potential(r*r, xi) - (q*q/(4*r*r) if q else 0.)
    small = brentq(fun, 1e-12*a, _circular(q, xi)) if q else 0.
    ph = (_XG+1) * np.pi / 2
    mid, width = (a+small)/2, (a-small)/2
    r = mid-width*np.cos(ph)
    return q + 2*float(np.dot(_WG, np.sqrt(np.maximum(0,fun(r))) * width*np.sin(ph)))


def _circular(q, xi):
    return brentq(lambda u: 2*u*u*math.sqrt(1+(u**4-u*u)/xi)-q, 0, 4)


@lru_cache(maxsize=256)
def turning(n, q, xi):
    if n == 0:
        return 0.
    low = _circular(abs(q), xi)*(1+1e-7) if q else 1e-12
    return brentq(lambda a: oscillator_action(a, q, xi)-n, low, 4, xtol=2e-13)


def _noise(dim):
    rng = np.random.default_rng(7133)
    modes = rng.integers(1, 13, size=(26,dim))
    if dim == 2:
        modes[:,1] *= rng.choice([-1,1], size=len(modes))
    return modes, rng.uniform(0, 2*np.pi, len(modes)), rng.normal(size=len(modes))


def simulate(xi, ratio, density_ratio, dimension, radius_ratio=None, *, refine_space=1,
             refine_time=1, end=None, max_2d_n=384, sponge=False, box_scale=1., physical_noise=False):
    """Independent spatial/temporal refinements preserve the physical box and seed."""
    d = dimension
    ell = ell0(xi)
    is_drop = radius_ratio is not None
    nref = pure_sat(xi) if is_drop or xi == .5 else 1.5/(1-.75/xi)
    n0 = density_ratio*nref
    q0 = n0*(ratio-1)/(ratio+1)
    radius = radius_ratio*ell if is_drop else None
    # Include broad empty space; stop if edge contamination is observed.
    seed_L = (4*radius+16*ell) if is_drop else 28*ell
    L = seed_L*box_scale
    if sponge and not is_drop:
        raise ValueError("Sponge is only meaningful for an isolated drop")
    goal_dx = min(1.30, ell/6) if d == 1 else ell/4
    N = next_fast_len(math.ceil(L/goal_dx))
    if d == 2:
        N = min(N, max_2d_n)
    N *= refine_space
    dx = L/N
    nominal_dt = (.56 if xi == 100 else .25 if xi == 10 else .065) / refine_time
    # Make carrier-harmonic and strong-force integration finer at xi <= 10.
    t_end = float(end if end is not None else (16*xi if xi >= 10 else 90))
    steps = math.ceil(t_end/nominal_dt)
    dt = t_end/steps
    k = 2*np.pi*fftfreq(N,d=dx)
    k2 = k*k if d == 1 else k[:,None]**2+k[None,:]**2
    x = (np.arange(N)-N//2)*dx
    coords = (x,) if d == 1 else (x[:,None], x[None,:])
    r2 = sum(c*c for c in coords)
    r = np.sqrt(r2)
    omega = np.sqrt(1+k2)
    cos, sin = np.cos(dt*omega), np.sin(dt*omega)
    sin_over, sin_times = sin/omega, -sin*omega

    modes, phases, weights = _noise(d)
    noise_L = 28*ell if is_drop and physical_noise else seed_L
    noise = sum(w*np.cos((2*np.pi/noise_L)*sum(int(m)*xj for m,xj in zip(mode,coords))+p)
                for mode,p,w in zip(modes,phases,weights))
    noise /= math.sqrt(.5*np.dot(weights,weights))
    if is_drop:
        dense = .5*(1-np.tanh((r-radius)/ell))
        axis = np.linspace(0, n0, 193)
        a = np.interp(n0*dense, axis, [turning(float(n),0,xi) for n in axis])
        carrier_q = 1e-3*n0*dense*noise
        carrier_q -= np.sum(carrier_q)/np.sum(dense)*dense
        bulk = r < radius
        edge = np.logical_or.reduce(np.broadcast_arrays(*[abs(z)>.46*L for z in coords]))
    else:
        a = np.full((N,)*d, turning(n0,q0,xi))
        carrier_q = q0+1e-3*n0*noise
        bulk = edge = None
    u = np.asarray(a,dtype=complex)
    v = -1j*np.divide(carrier_q,2*a,out=np.zeros_like(a),where=a>1e-12)
    if sponge:
        # C^1 onset and smooth velocity damping; dissipation is measured exactly for this substep.
        box_r = np.maximum.reduce(np.broadcast_arrays(*[abs(c)/(L/2) for c in coords]))
        gamma = .18*np.maximum(0.,(box_r-.72)/.28)**2
        damp = np.exp(-.5*dt*gamma)
        damp_q_loss = 1.-damp
        damp_h_loss = 1.-damp*damp
    lost_h=lost_q=0.
    def damping():
        nonlocal lost_h,lost_q
        if sponge:
            lost_h += float(np.sum(abs(v)**2*damp_h_loss))
            lost_q += float(np.sum((-2*np.imag(u.conj()*v))*damp_q_loss))
            v[:] *= damp
    # Uniform unseeded mismatch can be computed directly by radial action quadrature;
    # finite run has exact center profile up to the tabulation/tanh tail and tiny seed.
    a0 = turning(n0,q0,xi)
    action_mismatch = oscillator_action(a0,q0,xi)/n0-1
    eps = np.finfo(float).tiny
    high = k2>=3
    shell_resolved = bool(np.pi/dx >= 1.2*math.sqrt(3.))
    near_nyquist = k2 >= (.75*np.pi/dx)**2
    if is_drop:
        center = r < max(radius/3,dx)
    else:
        center = None

    names = ('t','separation','separation_excess','n_effective_ratio','free_action_ratio',
             'energy_error','charge_error','high_k_energy_fraction','near_nyquist_energy_fraction','edge_energy_fraction',
             'core_energy_fraction','core_purity','candidate_energy_fraction','center_charge_sign',
             'positive_candidate_components','negative_candidate_components','candidate_distance_over_ell')
    names += ('center_energy_ratio','center_action_proxy','rms_radius_over_ell','positive_energy_fraction','negative_energy_fraction',
              'retained_energy_fraction','absorbed_energy_fraction','absorbed_signed_charge_over_action')
    trace = {name: [] for name in names}
    Q0 = H0 = A0 = F0 = C0 = None
    snapshots = None

    def measure(t, terminal=False):
        nonlocal Q0,H0,A0,F0,C0,snapshots
        uh,vh = fftn(u),fftn(v)
        kinetic = sum(np.abs(ifftn(1j*k.reshape(tuple(N if ax==j else 1 for ax in range(d)))*uh))**2
                      for j in range(d))
        e = kinetic+abs(v)**2+potential(abs(u)**2,xi)
        q = -2*np.imag(u.conj()*v)
        # Rest-frame free carrier projection is a *proxy*, not a particle count.
        p = abs(u)**2+abs(v)**2
        H = float(e.sum())
        Q = float(q.sum())
        pot_scale = float(p.sum())
        spec = abs(vh)**2+(omega*abs(uh))**2
        free_action = float((spec/omega).sum())
        high_fraction = float(spec[high].sum()/spec.sum()) if shell_resolved else None
        if H0 is None:
            H0,Q0,A0,F0 = H,Q,pot_scale,free_action
            C0 = float(np.mean(e[center])) if is_drop else 1.
        S = float(abs(q).sum()/max(eps,pot_scale))
        excess = (S-abs(Q)/max(pot_scale,eps))/max(eps,1-abs(Q)/max(pot_scale,eps))
        fedge = float(e[edge].sum()/H) if is_drop else 0.
        fcore = float(e[bulk].sum()/H0) if is_drop else 1.
        core_purity = float(abs(q[bulk]).sum()/max(eps,p[bulk].sum())) if is_drop else S
        # Do not count rarefied tails or isolated near-vacuum pure pulses as dense domains.
        charged = (abs(q)>=.80*p) & (p>=.20*nref)
        neg = charged & (q<0)
        pos = charged & (q>0)
        cand_e = float(e[charged].sum()/H0)
        if is_drop:
            lp,np0 = label(pos)
            lm,nm0 = label(neg)
            def valid(labels, total):
                sums = np.bincount(labels.ravel(), weights=e.ravel(), minlength=total+1)
                sums[0]=0.
                ids = np.flatnonzero(sums>.005*H0)
                if not len(ids):
                    return 0, None
                largest = labels == ids[np.argmax(sums[ids])]
                return len(ids), np.array([np.sum(c*e*largest)/max(eps,np.sum(e*largest)) for c in coords])
            np_,cp = valid(lp,np0)
            nm_,cm = valid(lm,nm0)
            dist = (float(np.linalg.norm(cp-cm)/ell) if cp is not None and cm is not None else None)
            central_sign = int(np.sign(q[(N//2,)*d]))
        else:
            np_,nm_,dist,central_sign = 0,0,None,0
        measured=(t,S,excess,pot_scale/A0,free_action/F0,abs((H+lost_h)/H0-1),abs(Q+lost_q-Q0)/A0,
                  high_fraction,float(spec[near_nyquist].sum()/spec.sum()),fedge,fcore,core_purity,cand_e,central_sign,
                  np_,nm_,dist,(float(np.mean(e[center]))/max(eps,C0) if is_drop else 1.),
                  (float(np.mean(p[center])) if is_drop else float(np.mean(p))),
                  (math.sqrt(float(np.sum(r2*e)/H))/ell if is_drop else 0.),
                  float(e[pos].sum()/H0),float(e[neg].sum()/H0),H/H0,lost_h/H0,lost_q/A0)
        for key,value in zip(names,measured):
            trace[key].append(value)
        if terminal:
            snapshots = dict(center_line_x_over_ell=(x/ell).tolist(),
                             center_line_q=(q if d==1 else q[:,N//2]).tolist(),
                             center_line_n_proxy=(p if d==1 else p[:,N//2]).tolist())
        return fedge

    measure(0.)
    sample_stride = max(1, min(round(steps/105), round((max(1,xi/10))/dt)))
    censored = False
    for i in range(1,steps+1):
        damping()
        rho = abs(u)**2
        v += (.5*dt/xi)*(rho-rho*rho)*u
        uh,vh = fftn(u),fftn(v)
        u = ifftn(cos*uh+sin_over*vh)
        v = ifftn(cos*vh+sin_times*uh)
        rho = abs(u)**2
        v += (.5*dt/xi)*(rho-rho*rho)*u
        damping()
        if i%sample_stride == 0 or i == steps:
            fedge = measure(i*dt, terminal=(i==steps))
            if is_drop and not sponge and fedge > .003:
                censored=True
                break
    # End-sample cadence and persistence are explicit and never backfilled with the linear e-fold time.
    signal = np.array(trace['separation_excess'])
    if is_drop:
        both = (np.array(trace['positive_candidate_components'])>0) & (np.array(trace['negative_candidate_components'])>0)
        qualified = (signal>=.80) & both
    else:
        qualified = signal>=.80
    tp = np.asarray(trace['t'])
    tau, lifetime = None, 0.
    for i in range(len(tp)):
        j = np.searchsorted(tp, tp[i]+max(12,2*xi))
        if j<len(tp) and qualified[i:j+1].all():
            if tau is None:
                tau = float(tp[i])
            lifetime = max(lifetime,float(tp[j]-tp[i]))
            k_end = i
            while k_end+1<len(tp) and qualified[k_end+1]:
                k_end +=1
            lifetime = max(lifetime,float(tp[k_end]-tp[i]))
    valid = max(trace['energy_error'])<.03 and max(trace['charge_error'])<1e-9
    cls = None
    if is_drop:
        if censored or not valid:
            cls = 'unresolved'
        elif tau is not None:
            cls = 'B_candidate'  # charge segregation, not confirmed Q-ball branches
        elif trace['core_energy_fraction'][-1]<.2 and trace['candidate_energy_fraction'][-1]<.15:
            cls = 'C_candidate'
        else:
            cls = 'A_or_pending'  # finite-time and cannot distinguish mixed vs oscillatory relic
    return dict(xi=xi, ratio=ratio, dimension=d, density_ratio=density_ratio, radius_ratio=radius_ratio,
                n0=n0, n0_in_tree_units=n0/1.5, n_sat_used=nref, q0_target=q0,
                ell0=ell,L=L,N=N,dx=dx,dt=dt, seed_rms_fraction=.001, physical_noise=physical_noise, action_mismatch=action_mismatch,
                t_end=float(tp[-1]), target_t_end=t_end, tau_sep=tau,
                time_unit='M*t', persistence_window=max(12.,2*xi), class_label=cls, boundary='velocity_sponge' if sponge else 'periodic', censored_edge=censored, conservation_ok=valid,
                max_energy_error=max(trace['energy_error']),max_charge_error=max(trace['charge_error']),
                separation_final=trace['separation'][-1],candidate_lifetime=lifetime,
                hard_4to2_shell_with_20pct_nyquist_margin=shell_resolved,
                high_k_energy_final=trace['high_k_energy_fraction'][-1],
                final_candidate_energy_fraction=trace['candidate_energy_fraction'][-1],
                trace=trace, final_slice=snapshots)


def run_periodic(*, xis=XI, dimensions=(1,2), densities=DENS, ratios=(1.,2.), **options):
    return [simulate(xi, ratio, n, d, **options)
            for xi in xis for d in dimensions for n in densities for ratio in ratios]


def run_droplets(*, xis=(100.,), dimensions=(1,2), densities=DROP_DENS, radii=RADII, **options):
    return [simulate(xi,1.,n,d,r,**options)
            for xi in xis for d in dimensions for n in densities for r in radii]


def long_cases():
    """Predefined follow-ups, with result horizon distinct from the full short screen."""
    cases = [(100.,1.,n,1,r) for n,r in [(1.,None),(1.2,None),(.7,None),(.8,5.),
                                           (1.3,5.),(1.6,15.),(1.6,40.)]]
    cases += [(10.,1.,1.2,1,None),(.5,1.,1.2,1,None)]
    cases += [(100.,1.,1.2,2,None),(100.,1.,1.3,2,5.)]
    return cases


def open_cases():
    return [(100.,1.,n,d,r) for n,d,r in [(0.8,1,5.),(1.3,1,5.),(1.6,1,15.),
                                           (1.6,1,40.),(1.3,2,5.),(1.6,2,15.)]]


LONG_PERIODIC_REFINEMENTS = (('space', {'refine_space': 2}),
                             ('time', {'refine_time': 2}))
BAND_CASES = ((1.3, 15.), (1.6, 15.), (1.6, 40.))

OPEN_REFINEMENTS = (('base', {}), ('space', {'refine_space': 2}),
                    ('time', {'refine_time': 2}), ('box', {'box_scale': 1.5}))


def run_extensions():
    """Reproduce the prespecified long runs and sponge sensitivity check."""
    long = [simulate(*args, end=160*args[0] if args[0]>=10 else 500.)
            for args in long_cases()]
    opened = [simulate(*args, end=120*args[0] if args[3]==1 else 80*args[0], sponge=True)
              for args in open_cases()]
    refinements = {name: simulate(100.,1.,1.6,1,15.,end=16000.,sponge=True,**options)
                   for name, options in OPEN_REFINEMENTS}
    period_ref = {name: simulate(100.,1.,1.2,1,end=16000.,**opt)
                  for name,opt in LONG_PERIODIC_REFINEMENTS}
    band = [simulate(100.,1.,n,1,r,end=12000.,sponge=True,physical_noise=True)
            for n,r in BAND_CASES]
    return dict(long_periodic_refinement=period_ref,
                fixed_spinodal_seed_droplets=band,
                long_periodic=[z for z in long if z['radius_ratio'] is None],
                long_droplets=[z for z in long if z['radius_ratio'] is not None],
                open_droplets=opened, open_refinement=refinements)


def convergence():
    ans = []
    for xi, n, d, r in ((100.,1.,1,None),(.5,1.,1,None),(100.,1.3,1,5.),(100.,1.2,2,None)):
        opts = dict(end=8*xi if xi>=10 else 60.)
        base=simulate(xi,1.,n,d,r,**opts)
        x=simulate(xi,1.,n,d,r,refine_space=2,**opts)
        t=simulate(xi,1.,n,d,r,refine_time=2,**opts)
        rows=(base,x,t)
        ends = [j['t_end'] for j in rows]
        errs=[abs(j['separation_final']-base['separation_final']) for j in rows[1:]]
        passed = (all(j['conservation_ok'] for j in rows) and max(errs)<.08 and max(ends)-min(ends)<1e-8)
        ans.append(dict(xi=xi,dimension=d,density_ratio=n,radius_ratio=r,base=base,space=x,time=t,
                        max_final_separation_discrepancy=max(errs),passed=passed))
    return ans
