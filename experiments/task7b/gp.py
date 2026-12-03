"""Task 7B: split-step Gross-Pitaevskii dynamics in tree surface units.

x0 = 4 sqrt(c6)/(sqrt(3) lambda4), t0=2 M x0**2, nref=2 M rho_sat(tree).
2D energies are per unit suppressed dimension in this dimensional reduction.
Baseline runs contain no absorbers, damping, clipping, or number-changing terms.
Optional sponge runs separately account for mass crossing into the buffer.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy import fft, ndimage

XI = 100.0
DENSITIES = (0.5, 0.6, 0.7, 0.85, 1.0, 1.2)
DROP_DENSITIES = (0.6, 0.8, 1.0, 1.3, 1.6)
RADII = (5, 15, 40)


def coefficients(xi=XI):
    return 2.0, 1.0-0.75/xi, 9.0-45.0/(8*xi)


def local_energy(x, y, coeff):
    a, b, c = coeff
    return -a*(x*x + 4*x*y + y*y) + b*(x**3+y**3) + c*x*y*(x+y)


def potentials(x, y, coeff):
    a, b, c = coeff
    return (-a*(2*x+4*y) + 3*b*x*x + c*y*(2*x+y),
            -a*(2*y+4*x) + 3*b*y*y + c*x*(2*y+x))


def spin_mode(density, ratio, k, coeff):
    a, b, c = coeff
    x, y = density*ratio/(1+ratio), density/(1+ratio)
    hessian = np.array([[-2*a+6*b*x+2*c*y, -4*a+2*c*(x+y)],
                        [-4*a+2*c*(x+y), -2*a+6*b*y+2*c*x]])
    sqrt = np.sqrt([x,y])
    eig, vec = np.linalg.eigh(hessian*sqrt[:,None]*sqrt[None,:])
    omega2 = k*k*(k*k+2*eig[0])
    return float(eig[0]), float(omega2), sqrt*vec[:,0]


def spectral_grid(dim, nx, length):
    x = np.arange(nx)*length/nx-length/2
    k = 2*np.pi*fft.fftfreq(nx, d=length/nx)
    if dim == 1:
        return (x,), k*k
    return (x[:,None], x[None,:]), k[:,None]**2+k[None,:]**2


def seeded_noise(grid, length, seed, radius):
    """Resolution-independent smooth random field; no per-grid white noise.

    Integer Fourier wavevectors, uniform phases, Gaussian amplitudes,
    24/40 random trials in 1D/2D; the sampled field is RMS-normalized.
    The factor 1e-3 used by simulate is a density rather than amplitude seed.
    """
    rng = np.random.default_rng(seed)
    cutoff = max(4, int(length/5))
    out = 0.0
    for i in range(24 if len(grid)==1 else 40):
        ks = rng.integers(-cutoff, cutoff+1, size=len(grid))
        if not np.any(ks):
            continue
        phase = sum(2*np.pi*k*x/length for k,x in zip(ks,grid))
        out += rng.normal()*np.cos(phase+rng.uniform(0,2*np.pi))
    return out / np.sqrt(np.mean(out*out))


def _component_summary(mask, charge, energy, grid, dv, expected_sign):
    # Rows only used for droplets; crossing the box edge invalidates classification.
    labels, count = ndimage.label(mask)
    if count == 0:
        return []
    summaries = []
    for j, slices in enumerate(ndimage.find_objects(labels), 1):
        local = labels[slices] == j
        q = charge[slices][local]*expected_sign
        if q.size < 3:
            continue
        positions = [float(np.average(np.broadcast_to(x, charge.shape)[slices][local], weights=q))
                     for x in grid]
        summaries.append(dict(charge=float(expected_sign*q.sum()*dv),
                              centroid_ell0=positions,
                              energy_with_rest=float(energy[slices][local].sum()*dv),
                              cells=int(q.size)))
    return summaries


def simulate(dim, density_ratio, ratio=1.0, radius=None, nx=None, dt=None,
             end=None, seed=732, mode=None, length=None, sponge=False):
    """Evolve FFT Strang scheme; record integrated and local diagnostics."""
    coeff = coefficients()
    a,b,c = coeff
    rho = density_ratio/(b if radius is None else 1)
    length = length or (48.0 if radius is None else max(56., 2*radius+56.))
    if nx is None:
        if radius is None:
            nx = 256 if dim==1 else 128
        elif dim==1:
            nx = 512 if radius==40 else 384
        else:
            nx = 192 if radius==40 else (128 if radius==15 else 96)
    if end is None:
        end = (120. if density_ratio == 0.7 else 48.) if radius is None else 36.
    if dt is None:
        # Stay clear of the high Fourier-mode splitting resonances. At high
        # density the phase kick also needs a smaller step for energy accuracy.
        max_k2=dim*(np.pi*nx/length)**2
        dt = min(0.0125,1.25/max_k2,0.003125 if density_ratio>=1.0 else 0.0125)
    grid,k2 = spectral_grid(dim,nx,length)
    dv = (length/nx)**dim
    axes = tuple(range(1,dim+1))
    fftn = lambda z: fft.fftn(z, axes=axes)
    ifftn = lambda z: fft.ifftn(z, axes=axes)
    rad = np.sqrt(sum(x*x for x in grid))
    cheby = np.maximum.reduce(np.broadcast_arrays(*[np.abs(x) for x in grid]))
    edge = cheby > 0.44*length
    if sponge:
        assert radius is not None and radius+4 < 0.35*length
        sponge_rate=4.0*np.clip((cheby/length-0.35)/0.15,0,None)**3
        damping=np.exp(-0.5*dt*sponge_rate)
        loss_factor=1.0-damping**2
    lost=np.zeros(2)
    x,y = rho*ratio/(1+ratio),rho/(1+ratio)
    if mode is None:
        noise = seeded_noise(grid,length,seed,radius)
        profile = 1 if radius is None else 0.5*(1-np.tanh((rad-radius)/1.0))
        density = np.broadcast_to(np.stack(np.broadcast_arrays(x*profile*(1+1e-3*noise),
                                                               y*profile*(1-1e-3*noise))), (2,)+(nx,)*dim).copy()
        # Enforce target fraction without exciting a k=0 sampling fluctuation.
        target = np.array([x,y]) * np.broadcast_to(profile, (nx,)*dim).mean()
        density *= (target / density.reshape(2,-1).mean(axis=1)).reshape((2,)+(1,)*dim)
        mode_vec = None
    else:
        assert radius is None
        k = 2*np.pi*mode/length
        _,omega2,mode_vec = spin_mode(rho,ratio,k,coeff)
        wave = np.broadcast_to(np.cos(k*grid[0]),(nx,)*dim)
        density = np.array([x,y]).reshape((2,)+(1,)*dim) + 1e-6*rho*mode_vec.reshape((2,)+(1,)*dim)*wave
    z = np.sqrt(density).astype(np.complex128)
    n0 = density.reshape(2,-1).sum(axis=1)*dv
    n0sum = n0.sum()
    phase = np.exp(-1j*dt*k2)

    def absorb(data):
        lost[:] += (np.abs(data)**2*loss_factor).reshape(2,-1).sum(axis=1)*dv
        data *= damping

    def step(data):
        if sponge:
            absorb(data)
        for j in range(2):
            v = potentials(np.abs(data[0])**2,np.abs(data[1])**2,coeff)
            data *= np.exp(-0.5j*dt*np.asarray(v))
            if j==0:
                data = ifftn(fftn(data)*phase)
        if sponge:
            absorb(data)
        return data

    times=[]; seps=[]; dense=[]; edge_fraction=[]; peak=[]; pure_pair=[]; h_drift=[]; mass_drift=[]; amplitudes=[]; highk=[]
    lost_fraction=[]; retained_energy=[]; components=[]; energy_frac=None; mixed_fraction=None; sep_distance=None
    elapsed_samples=max(1,round(0.25/dt))
    nsteps=round(end/dt)
    reference_energy=None
    reference_abs=None
    rest_energy=32*XI/3
    n_mix_sat=3*a/(b+c)
    kmax_per_axis=np.pi*nx/length
    high_cut=(k2>(0.75*kmax_per_axis)**2)
    for it in range(nsteps+1):
        if it % elapsed_samples == 0 or it == nsteps:
            dens=np.abs(z)**2
            n=dens.sum(axis=0)
            q=dens[0]-dens[1]
            u=local_energy(*dens,coeff)
            zh=fftn(z)
            kmass=np.abs(zh)**2
            kin_total=(kmass*k2).sum()/(nx**dim)
            ene=(kin_total+u.sum())*dv
            if reference_energy is None:
                reference_energy=ene
                reference_abs=(kin_total+np.abs(u).sum())*dv
                reference_abs=max(reference_abs, a*rho*n0sum)
            h_drift.append(float(abs(ene-reference_energy)/max(reference_abs,1e-20)))
            mass_drift.append(float(np.max(np.abs((dens.reshape(2,-1).sum(axis=1)*dv+lost)/n0-1))))
            lost_fraction.append(float(lost.sum()/n0sum))
            retained_energy.append(float((ene+rest_energy*n.sum()*dv)/(reference_energy+rest_energy*n0sum)))
            highk.append(float(kmass[:,high_cut].sum()/kmass.sum()))
            contrast=np.divide(q,n,out=np.zeros_like(q),where=n>0)
            # Vacuum tails cannot constitute pure domains.
            occupied=n>=0.50*n_mix_sat
            pmask=occupied & (contrast>=0.80)
            mmask=occupied & (contrast<=-0.80)
            pure_pair.append(bool(min(n[pmask].sum()*dv/n0[0],n[mmask].sum()*dv/n0[1])>=0.10))
            times.append(float(it*dt))
            seps.append(float(np.abs(q).sum()/n.sum()))
            dense.append(float(n[occupied].sum()*dv/n0sum))
            edge_fraction.append(float(n[edge].sum()/n.sum()))
            peak.append(float(np.max(n)))
            if mode is not None:
                proj=(dens*np.broadcast_to(np.cos(k*grid[0]),n.shape)).reshape(2,-1).mean(axis=1)
                amplitudes.append(float(np.dot(proj,mode_vec)/np.dot(mode_vec,mode_vec)*2))
            if radius is not None and it == nsteps:
                grad=sum((np.abs(ifftn(1j*kv*zh))**2).sum(axis=0)
                         for kv in spectral_wavenumbers(dim,nx,length))
                econ=rest_energy*n+u+grad
                components=_component_summary(pmask,q,econ,grid,dv,1)+_component_summary(mmask,q,econ,grid,dv,-1)
                energy_frac=float(econ[pmask|mmask].sum()*dv/(reference_energy+rest_energy*n0sum))
                mixed_fraction=float(n[occupied & ~(pmask|mmask)].sum()/max(n[occupied].sum(),1e-20))
                plus=[row for row in components if row['charge']>0]
                minus=[row for row in components if row['charge']<0]
                if plus and minus:
                    p=max(plus,key=lambda row:row['charge'])
                    m=min(minus,key=lambda row:row['charge'])
                    sep_distance=float(np.linalg.norm(np.subtract(p['centroid_ell0'],m['centroid_ell0'])))
        if it < nsteps:
            z = step(z)
    assert np.all(np.isfinite(seps)), 'nonfinite GP output'
    assert max(mass_drift) < 1e-8, 'GP number conservation failure'
    # Purity must be simultaneous on both signs, with at least 1 t0 persistence.
    valid=np.asarray(pure_pair)
    if radius is not None:
        valid &= (np.asarray(edge_fraction)<0.01)
    needed=max(2,math.ceil(1/(dt*elapsed_samples))+1)
    starts=np.flatnonzero(np.convolve(valid.astype(int), np.ones(needed,dtype=int),mode='valid')==needed) if valid.size>=needed else []
    sep_time=times[starts[0]+needed-1] if len(starts) else None
    tail=slice(max(0,len(times)-needed),None)
    quality_ok = max(highk)<0.003 and (sponge or max(h_drift)<0.02)
    if radius is not None:
        # Finite-time labels: pure domains must persist through the measured tail.
        if max(edge_fraction)>0.01 or not quality_ok:
            outcome='U'
        elif np.all(valid[tail]):
            outcome='B'
        elif not np.any(valid[tail]) and max(dense[tail])<0.15:
            outcome='C'
        elif not np.any(valid[tail]) and min(dense[tail])>=0.35:
            outcome='A'
        else:
            outcome='U'
    else:
        outcome=None
    trailing_start = int(np.flatnonzero(~valid)[-1])+1 if np.any(~valid) else 0
    return dict(engine='GP',dim=dim,xi=XI,density_ratio=density_ratio,mixture_ratio=ratio,
                initial_density_nref=rho,radius=radius,nx=nx,box_ell0=length,dt_t0=dt,seed=seed,
                separation_time_t0=sep_time,separation_final=seps[-1],time_t0=times,separation=seps,
                dense_mass_fraction=dense,edge_mass_fraction=edge_fraction,peak_nref=peak,pure_pair=pure_pair,
                outcome=outcome, quality_ok=quality_ok, max_particle_error=max(mass_drift),
                max_energy_scaled_error=None if sponge else max(h_drift),
                sponge=sponge, cumulative_absorbed_particle_fraction=lost_fraction,
                retained_energy_with_rest_fraction=retained_energy,
                max_high_k_mass_fraction=max(highk), final_components=components,
                pure_mask_energy_fraction=energy_frac, residual_dense_mixed_fraction=mixed_fraction,
                leading_opposite_centroid_distance_ell0=sep_distance,
                pair_persistent_to_end_lower_bound_t0=(times[-1]-times[trailing_start] if len(starts) and np.all(valid[tail]) else None),
                energy_cut_note='pure mask only; not a bound Q-ball yield',mode_amplitude=amplitudes)


def spectral_wavenumbers(dim,nx,length):
    k=2*np.pi*fft.fftfreq(nx,d=length/nx)
    return (k,) if dim==1 else (k[:,None],k[None,:])


def check_linear():
    result=[]
    coeff=coefficients()
    for rho,ratio in product((0.6,0.85,1.2),(1.,2.)):
        n=rho/coeff[1]
        eig,_,_=spin_mode(n,ratio,0,coeff)
        if eig<0:
            m=max(1,round(48/(2*np.pi)*np.sqrt(-eig)))
        else:
            m=2
        k=2*np.pi*m/48
        _,w2,_=spin_mode(n,ratio,k,coeff)
        rate=np.sqrt(abs(w2))
        end=min(70.0,(4.0 if w2<0 else 2*np.pi)/max(rate,0.01))
        row=simulate(1,rho,ratio,mode=m,nx=128,dt=0.0125,end=end)
        ts=np.array(row['time_t0'])
        amp=np.array(row['mode_amplitude'])/row['mode_amplitude'][0]
        theory=np.cosh(rate*ts) if w2<0 else np.cos(rate*ts)
        err=float(np.max(np.abs(amp-theory))/max(np.max(np.abs(theory)),1))
        assert err<0.018, (rho,ratio,err)
        if ratio==1:
            expected=k*k*(k*k+n*(4-(coeff[2]-3*coeff[1])*n))
            assert abs(expected-w2)<1e-12, 'equal mixture disagrees with 7A dispersion'
        if w2<0:
            mask=ts>=0.65*ts[-1]
            fitted=float(np.polyfit(ts[mask],np.arccosh(np.maximum(amp[mask],1)),1)[0])
        else:
            from scipy.optimize import minimize_scalar
            fitted=float(minimize_scalar(lambda w: np.sum((amp-np.cos(w*ts))**2),
                                        bounds=(0.8*rate,1.2*rate),method='bounded').x)
        fit_err=float(abs(fitted/rate-1))
        assert fit_err<0.02, (rho, ratio, fit_err)
        result.append(dict(density_ratio=rho,mixture_ratio=ratio,k_ell0=k,omega2_t0=w2,
                           predicted_rate_t0=float(rate),fitted_rate_t0=fitted,max_curve_error=err,
                           fit_fractional_error=fit_err, unstable=bool(w2<0)))
    return result


def _periodic_case(params):
    return simulate(*params)


def _droplet_case(params):
    dim, rho, radius = params
    return simulate(dim, rho, radius=radius)


def _cases(function, grid):
    workers = int(os.environ.get("TASK7B_GP_WORKERS", "1"))
    if workers <= 1:
        return list(map(function, grid))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, grid))


def run_periodic():
    return _cases(_periodic_case, product((1, 2), DENSITIES, (1., 2.)))


def run_droplets():
    return _cases(_droplet_case, product((1, 2), DROP_DENSITIES, RADII))


def _open_case(params):
    dim, rho, radius = params
    return simulate(dim, rho, radius=radius, sponge=True)


def run_open_checks():
    # Selected previously censored closed cases, not a refit of thresholds.
    cases = ((1, 1., 40), (1, 1.3, 40), (1, 1.6, 15), (1, 1.6, 40),
             (2, 1.3, 5), (2, 1.6, 5))
    return _cases(_open_case, cases)


def _early_2d_case(spec):
    ratio, kind = spec
    nx = 256 if kind == 'space' else 128
    dt = 0.00125 if kind == 'time' else 0.0025
    return dict(refinement=kind, **simulate(2, 1.2, ratio, nx=nx, dt=dt, end=9.))


def early_2d_convergence():
    rows = _cases(_early_2d_case, product((1., 2.), ('base','space','time')))
    for ratio in (1., 2.):
        base, space, time = [r for r in rows if r['mixture_ratio']==ratio]
        assert all(r['quality_ok'] and r['max_particle_error']<1e-8 for r in (base,space,time))
        assert base['separation_time_t0'] is not None
        for finer in (space,time):
            assert finer['separation_time_t0'] is not None
            assert abs(finer['separation_time_t0']-base['separation_time_t0'])<=0.26
            assert abs(finer['separation_final']-base['separation_final'])<0.01
    return rows


def convergence():
    out=[]
    for dim,rho,radius in ((1,1.2,None),(2,1.3,5)):
        settings=dict(dim=dim,density_ratio=rho,radius=radius,nx=256 if dim==1 else 96,
                      dt=0.0025 if dim==1 else 0.0125,end=12. if dim==1 else 18.)
        coarse=simulate(**settings)
        space=simulate(**(settings|{'nx':2*settings['nx']}))
        time=simulate(**(settings|{'dt':settings['dt']/2}))
        fields=('nx','dt_t0','max_particle_error','max_energy_scaled_error','max_high_k_mass_fraction',
                'separation_time_t0','separation_final','outcome')
        pack=lambda r:{k:r[k] for k in fields}
        ds=abs(coarse['separation_final']-space['separation_final'])
        dt=abs(coarse['separation_final']-time['separation_final'])
        assert max(r['max_particle_error'] for r in (coarse,space,time))<1e-8
        assert max(r['max_energy_scaled_error'] for r in (coarse,space,time))<0.025
        assert ds<0.06 and dt<0.03, (dim,rho,radius,ds,dt)
        for fine in (space,time):
            tc,tf=coarse['separation_time_t0'],fine['separation_time_t0']
            assert (tc is None) == (tf is None)
            if tc is not None:
                assert abs(tc-tf)<0.8
        out.append(dict(dim=dim,density_ratio=rho,radius=radius,coarse=pack(coarse),space_refined=pack(space),
                        time_refined=pack(time),space_separation_difference=ds,time_separation_difference=dt))
    return out
