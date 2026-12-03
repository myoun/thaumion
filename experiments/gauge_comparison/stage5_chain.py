"""Conservative toy pulse -> ABC -> massive scalar -> ordinary atom chain."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment
from scipy.special import erfc, ndtr


ROOT = Path("results/gauge_comparison")
CANDIDATES = ("I_rank1_matched", "II_rank2_eta_0.5", "II_rank2_eta_1")
ATOMIC_E = np.array([0.0, .375])
# With m_e, alpha fixed in chosen reference units, H(1s,2s) states.
ATOMIC_RINV = np.array([[1., 8/(27*np.sqrt(2))], [8/(27*np.sqrt(2)), .25]])


@dataclass(frozen=True)
class Config:
    separation: float = 4.
    width_m: float = .65
    width_o: float = .65
    scalar_mass: float = .18
    mana_wilson: float = .04
    ordinary_wilson: float = .12
    scalar_channels: tuple = (1., 0.)
    modes: int = 160
    kmax: float = 11.
    duration: float = 58.
    idle: float = 36.
    tail: float = 28.
    area: float = np.pi/2
    step: float = .22
    rtol: float = 1e-8
    drive: bool = True
    ordinary_backreaction: bool = True
    independent_mana_sources: int = 1


def profiles(cfg):
    """Exact angular overlap of two Gaussian source Fourier profiles."""
    x,w=leggauss(cfg.modes)
    k=cfg.kmax*(1+x)/2
    w=w*cfg.kmax/2
    mu=k*np.sqrt(w/(2*np.pi**2))
    g=mu*np.exp(-.5*(cfg.width_m*k)**2)
    h=mu*np.exp(-.5*(cfg.width_o*k)**2)
    s=np.sinc(k*cfg.separation/np.pi)
    return np.sqrt(np.r_[k*k,k*k]+cfg.scalar_mass**2),np.r_[g,np.zeros(len(g))],np.r_[h*s,h*np.sqrt(np.maximum(0,1-s*s))]


def green(r,m,sigma):
    """Yukawa Green function convolved with Gaussian of RMS per axis sigma."""
    if r==0:
        u=m*sigma/np.sqrt(2)
        return np.sqrt(2/np.pi)/(4*np.pi*sigma)-m*np.exp(u*u)*erfc(u)/(4*np.pi)
    u=m*sigma/np.sqrt(2)
    v=r/(np.sqrt(2)*sigma)
    return np.exp(u*u)*(np.exp(-m*r)*erfc(u-v)-np.exp(m*r)*erfc(u+v))/(8*np.pi*r)


def free_checks():
    records=[]
    for n,kmax in ((100,10.),(160,11.),(320,13.)):
        c=Config(scalar_mass=0.,modes=n,kmax=kmax)
        w,m,o=profiles(c)
        R=c.separation
        sigma=np.hypot(c.width_m,c.width_o)
        ts=np.linspace(0,18,81)
        numerical=(1.-np.cos(ts[:,None]*w))@((m*o)/w**2)
        exact=(ndtr((ts-R)/sigma)-ndtr((ts+R)/sigma)-ndtr(-R/sigma)+ndtr(R/sigma))/(4*np.pi*R)
        records.append(dict(modes=n,kmax=kmax,max_abs_massless_step_error=float(np.max(abs(numerical-exact))),
                            time=ts.tolist(),numerical_response=numerical.tolist(),exact_response=exact.tolist()))
    return records


def geometry_benchmark():
    """Linear superposition with the same total imposed charge, no feedback."""
    out=[]
    for mu in (.0,.18,.5):
        for R in (2.,4.,8.):
            for offsets in ((0.,),(0.,0.,0.),(-2.,0.,2.),(-4.,0.,4.)):
                radii=[np.hypot(R,x) for x in offsets]
                out.append(dict(mass=mu,detect_center=R,transverse_offsets=offsets,
                                phi_per_minus_total_charge=float(np.mean([green(r,mu,np.sqrt(2)*.65) for r in radii])),
                                phi_per_minus_individual_charge=float(sum(green(r,mu,np.sqrt(2)*.65) for r in radii))))
    return out


def _lowest(H):
    _,u=np.linalg.eigh(H)
    return u[:,0]


def expect(psi,A):
    return float(np.vdot(psi,A@psi).real)


def field_feedback(E, src, cfg, w, gm, go):
    # Fixed-point stationary dressed state connected to uncoupled ground.
    z=np.zeros_like(w)
    nr=cfg.independent_mana_sources
    for _ in range(100):
        vm=_lowest(E+(gm@z)*src)
        vo=_lowest(np.diag(ATOMIC_E)+(go@z)*cfg.ordinary_wilson*ATOMIC_RINV)
        nm=expect(vm,src)
        no=cfg.ordinary_wilson*expect(vo,ATOMIC_RINV)
        target=-(nr*gm*nm+(go*no if cfg.ordinary_backreaction else 0.))/w**2
        res=float(np.linalg.norm(z-target))
        z=target
        if res<3e-13:
            return z,vm,vo,res
    raise RuntimeError("No self-consistent dressed initialization")


def _pulse(t,cfg,carrier,amplitude):
    T=cfg.duration
    tr=T+cfg.idle
    if 0<=t<=T:
        sign,x=1.,t
    elif tr<=t<=tr+T:
        sign,x=-1.,t-tr
    else:
        return 0.,0.
    a=np.pi*x/T
    return (sign*amplitude*np.sin(a)**2*np.cos(carrier*t),
            sign*amplitude*((np.pi/T)*np.sin(2*a)*np.cos(carrier*t)-
                             carrier*np.sin(a)**2*np.sin(carrier*t)))


def evolve(spectrum,which,cfg,carrier_offset=0.,save_trace=True):
    ene=np.asarray(spectrum['energies'],dtype=float)
    E=np.diag(ene-ene[0])
    dm=np.asarray(spectrum['gauge_z_dipole_matrices'],dtype=float)[which]
    s_channel=np.asarray(spectrum['scalar_source_matrices'],dtype=float)
    v=np.asarray(cfg.scalar_channels[:len(s_channel)])
    src=cfg.mana_wilson*np.einsum('a,aij->ij',v,s_channel)
    O=cfg.ordinary_wilson*ATOMIC_RINV
    n=len(ene)
    w,gm,go=profiles(cfg)
    q,psi,vh,stat_res=field_feedback(E,src,cfg,w,gm,go)
    initial_phi=[float(gm@q),float(go@q)]
    Ea=np.diag(ATOMIC_E)
    em, um=np.linalg.eigh(E+initial_phi[0]*src)
    _, assignment=linear_sum_assignment(-np.abs(um)**2)
    target=which+1
    carrier=em[assignment[target]]-em[assignment[0]]+carrier_offset
    amp=4*cfg.area/(abs(dm[0,target])*cfg.duration) if cfg.drive else 0.
    gain=cfg.independent_mana_sources
    M=len(w)
    y0=np.r_[psi,vh,q,np.zeros(M),0.,0.,0.].astype(complex)
    w2=w*w

    def unpack(y):
        return y[:n],y[n:n+2],y[n+2:n+2+M].real,y[n+2+M:n+2+2*M].real
    def rhs(t,y):
        a,b,u,p=unpack(y)
        phm,pho=gm@u,go@u
        F,Fdot=_pulse(t,cfg,carrier,amp)
        jm=gain*expect(a,src)
        jo=expect(b,O)
        drive_work=-gain*Fdot*expect(a,dm)
        return np.r_[-1j*((E+phm*src-F*dm)@a),
                     -1j*((Ea+pho*O)@b), p,
                     -w2*u-gm*jm-(go*jo if cfg.ordinary_backreaction else 0.),
                     drive_work,max(0.,drive_work),min(0.,drive_work)]

    tf=2*cfg.duration+cfg.idle+cfg.tail
    tst=np.unique(np.r_[np.linspace(0,tf,461),cfg.duration,cfg.duration+cfg.idle,
                        2*cfg.duration+cfg.idle])
    sol=solve_ivp(rhs,(0,tf),y0,t_eval=tst,method='DOP853',rtol=cfg.rtol,
                  atol=cfg.rtol/80,max_step=cfg.step)
    if not sol.success:
        raise RuntimeError(sol.message)

    def record(t,y):
        a,b,u,p=unpack(y)
        F,_=_pulse(t,cfg,carrier,amp)
        phm,pho=gm@u,go@u
        jm=gain*expect(a,src)
        jo=expect(b,O)
        e_m=gain*expect(a,E)
        e_o=expect(b,Ea)
        field_energy=.5*(p@p+(w*u)@(w*u))
        e_c=phm*jm+pho*jo
        et=e_m+e_o+field_energy+e_c-gain*F*expect(a,dm)
        o_now=Ea+pho*O
        o_v=np.linalg.eigvalsh(o_now)
        alpha=1/(1+cfg.ordinary_wilson*pho)
        j=gm*jm+(go*jo if cfg.ordinary_backreaction else 0.)
        shifted=u+j/w2
        return dict(t=float(t),drive=float(F),p_mana=(np.abs(a)**2).tolist(),
            phi_mana=float(phm),phi_ordinary=float(pho),
            alpha_over_far=float(alpha),
            clock_near_over_far=float((o_v[1]-o_v[0])/.375),
            atomic_p_exc_instantaneous=float(1-abs(np.vdot(_lowest(o_now),b))**2),
            source_expectation=float(jm),mana_bare_energy=float(e_m),atom_bare_energy=e_o,
            field_energy=float(field_energy),interaction_energy=float(e_c),energy_total=float(et),
            work=float(y[-3].real),positive_drive_work=float(y[-2].real),negative_drive_work=float(y[-1].real),
            field_excess_above_instantaneous_static=float(.5*(p@p+(w*shifted)@(w*shifted))),
            norm_error=float(max(abs(np.vdot(a,a)-1),abs(np.vdot(b,b)-1))))
    tr=[record(t,y) for t,y in zip(sol.t,sol.y.T)]
    first,last=tr[0],tr[-1]
    work_error=max(abs(r['energy_total']-first['energy_total']-r['work']) for r in tr)
    hold=[x for x in tr if cfg.duration+.65*cfg.idle <= x['t'] <= cfg.duration+cfg.idle]
    labels=['phi_mana','phi_ordinary','clock_near_over_far','alpha_over_far','source_expectation']
    plateau={k:float(np.mean([x[k]-first[k] for x in hold])) for k in labels}
    p_target=float(np.mean([x['p_mana'][target] for x in hold]))
    peak=max(x['p_mana'][target] for x in tr)
    return dict(config=asdict(cfg),driven_channel=which,carrier=float(carrier),amplitude=float(amp),
        stationary_solver_residual=stat_res,initial=first,final=last,hold_minus_initial=plateau,
        held_mana_target_population=p_target,peak_mana_target_population=peak,
        mean_hold_all_populations=np.mean([x['p_mana'] for x in hold],axis=0).tolist(),
        max_energy_work_residual=float(work_error),max_norm_error=max(x['norm_error'] for x in tr),
        propagation_green_angular_discrete=float((go/w2)@gm),
        propagation_green_analytic=float(green(cfg.separation,cfg.scalar_mass,np.hypot(cfg.width_m,cfg.width_o))),
        max_atomic_p_excitation_above_dressed=float(max(x['atomic_p_exc_instantaneous'] for x in tr)),
        trace=tr if save_trace else None)


def jobs(spectra):
    runs=[]
    for label,s in spectra.items():
        for ch in range(len(s['gauge_z_dipole_matrices'])):
            cfg=Config()
            tag=f'{label}/{ch}'
            runs.append((tag, s, ch, cfg, True))
    s=spectra['II_rank2_eta_1']
    c=Config()
    for tag,cfg in (
        ('II1/channel0_fine',replace(c,modes=250,step=.12,rtol=2e-10,kmax=14.)),
        ('II1/ordinary_no_feedback',replace(c,ordinary_backreaction=False)),
        ('II1/no_drive',replace(c,drive=False)),
        ('II1/no_mana_scalar',replace(c,mana_wilson=0.)),
        ('II1/heavier_mediator',replace(c,scalar_mass=.50)),
        ('II1/farther_detector',replace(c,separation=8.)),
        ('II1/triple_coincident_cluster',replace(c,independent_mana_sources=3)),
        ('II1/orthogonal_scalar_projection',replace(c,scalar_channels=(0.,1.))),
        ('II1/weak_mana_portal',replace(c,mana_wilson=.01)),
        ('II1/weak_ordinary_portal',replace(c,ordinary_wilson=.03)),
    ):
        runs.append((tag,s,0,cfg,True))
    runs.append(('II1/channel1_orthogonal_scalar_projection',s,1,replace(c,scalar_channels=(0.,1.)),True))
    for ch in (0,1):
        runs.append((f'II1/channel{ch}_opposed_Wilson_projection',s,ch,replace(c,scalar_channels=(1.,-1.)),True))
    for ch in (0,1):
        for side in (-1,1):
            runs.append((f'jacobian/{ch}/{side}',s,ch,replace(c,area=.8+side*.035),False))
    return runs


def _job(j):
    tag,s,ch,cfg,save=j
    r=evolve(s,ch,cfg,save_trace=save)
    print(tag,r['held_mana_target_population'],r['hold_minus_initial']['clock_near_over_far'],
          r['max_energy_work_residual'],flush=True)
    return tag,r


def read_spectra(root):
    s=json.loads((root/'emergent_properties/stage5_state_sources.json').read_text())
    result={}
    for key in CANDIDATES:
        r=[a for a in s['cases'] if a['candidate']==key and a['seed']==329 and np.allclose(a['mass_by_species'],[1,1,1])]
        if not r:
            raise ValueError('Source spectrum missing '+key)
        selected=next(x for x in r[0]['basis_ladder'] if x['form_pairs']==120)
        result[key]=selected['three_level']
    broken=next(a for a in s['cases'] if a['candidate']=='II_rank2_eta_1' and
                a['seed']==329 and np.allclose(a['mass_by_species'],[1,.9,1.1]))
    result['II_rank2_eta_1_unbalanced']=next(x['three_level'] for x in broken['basis_ladder'] if x['form_pairs']==120)
    return result


def output_jacobian(out):
    keys=['phi_ordinary','alpha_over_far','clock_near_over_far']
    jac=np.array([[(out[f'jacobian/{i}/1']['hold_minus_initial'][k]-
                   out[f'jacobian/{i}/-1']['hold_minus_initial'][k])/.07
                  for i in (0,1)] for k in keys])
    # These columns compare separate one-channel experiments around area .8;
    # not a Jacobian at a common two-channel operating point.
    scale=out['II_rank2_eta_1/0']['config']['ordinary_wilson']
    deriv=np.array([1,-scale,-2*scale])
    # At first order in the portal this is rank one for ANY operating point:
    # the ordinary matter model gets only the one scalar field value.
    linear=np.outer(deriv,jac[0,:])
    s=np.linalg.svd(linear,compute_uv=False)
    return dict(labels=keys,center_area=.8,area_step=.035,direct_finite_difference_columns=jac.tolist(),
        first_order_one_mediator_matrix=linear.tolist(),first_order_singular_values=s.tolist(),
        caveat='Columns are pulse-protocol tangents from separate one-channel experiments. First-order static dependence on a single scalar gives rank <=1. Atomic quantum history and retardation cause deviations from same-time algebraic readout; not evidence for independent control of four interactions.')


def dump(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


def figure(root,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for tag in ('II_rank2_eta_1/0','II_rank2_eta_1/1','II1/heavier_mediator','II1/farther_detector'):
        r=out[tag];tr=r['trace']
        t=[v['t'] for v in tr]
        ax[0,0].plot(t,[v['p_mana'][r['driven_channel']+1] for v in tr],label=tag)
        ax[0,1].plot(t,[v['phi_ordinary']-r['initial']['phi_ordinary'] for v in tr])
        ax[1,0].plot(t,[v['clock_near_over_far']-r['initial']['clock_near_over_far'] for v in tr])
        ax[1,1].plot(t,[v['energy_total']-r['initial']['energy_total']-v['work'] for v in tr])
    for a,title in zip(ax.flat,('Target mana population','Scalar at ordinary atom (change)',
                'Near/far clock ratio (change)','Energy minus external work')):
        a.set(xlabel='Time (common energy units)',title=title)
        a.grid(alpha=.2)
    ax[0,0].legend(fontsize=7)
    d=root/'figures'
    d.mkdir(exist_ok=True,parents=True)
    fig.savefig(d/'stage5_portal_chain.png',dpi=155);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    spectra=read_spectra(a.root)
    with ProcessPoolExecutor(max_workers=a.workers) as e:
        out=dict(e.map(_job,jobs(spectra)))
    common=dict(scalar='Massive canonical Klein--Gordon; angular-reduced 3D Fourier oscillator quadrature for two fixed Gaussian profiles. H_int=+phi_m S_m +phi_o S_o, giving (Box+m^2)phi=-J. No absorbing/synthetic damping.',
        atom='Hydrogen 1s/2s projection in m0, alpha0 matched illustrative energy ratios; bare mass fixed. Z_EM=1+c_phi phi and alpha/alpha_far=1/Z_EM; Hamiltonian retained to first order in phi. Clock is instantaneous projected eigenvalue gap divided by a fixed remote reference atom gap.',
        mana='Stage V Ritz sources and axis dipoles projected to g and the two main parity-selected L=1 levels (one for I); no real ionization, no radiative quantum decay or moving centers, no claim full Stage IV dynamics reproduced.',
        drive='Externally prescribed bare gauge pulse: one carrier and a phase-flipped return (or no drive); integrated work is not incident radiation or recovered radiation.',
        ritz_input_selection='Seed 329, 120 form pairs; equal masses except two unbalanced runs using m=(1,.9,1.1).',
        currents='Reciprocal default includes ordinary-atom feedback; one named one-way comparison deliberately leaves it out. Translations of fixed centers are held by an ideal stationary support: conserve energy including work, do not infer closed free-system momentum conservation.',
        length='Field length in c/(m0 alpha0^2), not Stage V internal Coulomb a0=1/(m0 alpha0). Smears are prescribed profiles for the effective point source, not computed form factors.',
        cutoff='Finite Gaussian profiles and radial quadrature; a field excess above the instantaneous static configuration is not a measured escaped radiation flux. No artificial boundary. Separate finite-k form factors or E1 channels not included in chain.',
        retarded_massless_step_check=free_checks(),linear_static_geometry=geometry_benchmark(),runs=out)
    source=a.root/'portals'
    dump(source/'stage5_portal_chain.json',common)
    dump(source/'stage5_accessible_response.json',output_jacobian(out))
    figure(a.root,out)


if __name__=='__main__':
    main()
