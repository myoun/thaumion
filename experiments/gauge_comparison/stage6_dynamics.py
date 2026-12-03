"""Reciprocal one-dimensional KG oscillator/COM benchmark and matched static anchor."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path('results/gauge_comparison')
CONTROL=ROOT/'control'
FIG=ROOT/'figures'


def emit(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def kg_run(*, length=128., nx=512, dt=.02, end=48., fixed=False, scalar_m=.45,
           smearing=.65, masses=(10.,16.), omega=(1.,1.), coupling=(.55,.55),
           positions=(-3.,3.), initial_internal_impulse=(1.,0.), window=20.,
           boundary_samples=True):
    """Closed Hamiltonian 1d periodic field with free mobile smooth sources.

    H=T_COM+H_osc+L/2 sum(|pi|²+Omega²|phi|²)+sum g y Phi_sigma(X).
    Periodic Fourier truncation translates exactly (no deposited-grid pinning);
    each source is a prescribed finite Gaussian spatial profile, not a point LD.
    """
    N=int(nx); L=float(length); space=L/N
    if not (0<window<L/2-1): raise ValueError('Window must be interior')
    x=np.array(positions,dtype=float); p=np.zeros(2)
    y=np.zeros(2); v=np.array(initial_internal_impulse,dtype=float)
    mass=np.array(masses,dtype=float); Om=np.array(omega,dtype=float); g=np.array(coupling,dtype=float)
    k=2*np.pi*np.fft.fftfreq(N,d=space); ss=k*k+scalar_m**2; w=np.sqrt(ss)
    filt=np.exp(-.5*(smearing*k)**2)
    if N%2==0: filt[N//2]=0. # omit unpaired Nyquist source, preserves real Fourier field
    u=np.zeros(N,dtype=complex); z=u.copy()
    nt=round(end/dt); dt=end/nt
    cos=np.cos(dt*w); sin=np.sin(dt*w)
    cy=np.cos(dt*Om); sy=np.sin(dt*Om)
    Xgrid=np.arange(N)*space-L/2
    mask=(Xgrid>=-window-1e-10)&(Xgrid<=window+1e-10)
    if np.sum(mask)<3 or abs(Xgrid[mask][0]+window)>1e-7 or abs(Xgrid[mask][-1]-window)>1e-7:
        raise ValueError('align the control surface with FFT grid')
    ltrace=np.exp(-1j*k*window); rtrace=np.exp(1j*k*window)
    tfmat=np.vstack((ltrace,rtrace))
    shift_grid=np.where(np.arange(N)%2==0,1.,-1.)
    support=np.zeros(2)
    static_kernel=((np.exp(1j*(x[:,None,None]-x[None,:,None])*k)*filt*filt/ss).sum(axis=-1).real)/L
    schur=np.diag(Om**2)-np.outer(g,g)*static_kernel
    # Displacement-independent conservative stability check: use max mutual covariance
    # equal to its coincident Cauchy-Schwarz limit, not initial separation.
    minimum_any_separation=float(np.linalg.eigvalsh(np.diag(Om**2)-np.outer(g,g)*static_kernel[0,0]).min())
    if minimum_any_separation<=0: raise ValueError('unbounded quadratic matter+field model')
    e0=.5*np.sum(v*v); input_preparation=e0
    flags=("time", "E_mana_internal", "E_ordinary_internal", "E_mana_COM", "E_ordinary_COM",
           "E_field_global", "E_interaction", "H_global", "H_inside_window", "net_escaped_energy",
           "outgoing_only_energy", "net_escaped_momentum", "p_mana", "p_ordinary", "p_field_global",
           "p_support", "p_total", "p_inside_window", "x_mana", "x_ordinary","field_H_inside")
    H={name:[] for name in flags}
    Eout=Eout_pos=Pout=0.
    E_boundary=P_boundary=E_positive=0.
    def eval_surface(h):
        nonlocal Eout,Eout_pos,Pout,E_boundary,P_boundary,E_positive
        PP,DD,UU=(a.real for a in (tfmat@z,tfmat@(1j*k*u),tfmat@u))
        cur=-PP*DD
        stress=.5*(PP*PP+DD*DD-scalar_m**2*UU*UU)
        flux=float(cur[1]-cur[0])
        pos_flux=float(max(cur[1],0)+max(-cur[0],0))
        momentum_flux=float(stress[1]-stress[0])
        Eout+=.5*h*(flux+E_boundary)
        Eout_pos+=.5*h*(pos_flux+E_positive)
        Pout+=.5*h*(momentum_flux+P_boundary)
        E_boundary,P_boundary,E_positive=flux,momentum_flux,pos_flux
    def force(h):
        phase=np.exp(1j*x[:,None]*k)*filt
        field=(phase@u).real
        slope=(phase@(1j*k*u)).real
        q=g*y
        impulse=-h*q*slope
        if fixed: support[:]+=impulse
        else: p[:]+=impulse
        v[:]-=h*g*field
        z[:]-=(h/L)*(q@phase.conj())
    def diagnostic(t):
        kcom=p*p/(2*mass); eosc=.5*(v*v+Om*Om*y*y)
        el=.5*L*float(np.sum(np.abs(z)**2+ss*np.abs(u)**2))
        pl=-L*float(np.vdot(z,1j*k*u).real)
        coupling_e=float((g*y)@(np.exp(1j*x[:,None]*k)*filt@u).real)
        f_E=f_P=0.
        if boundary_samples:
            pr,dx,ux=(np.fft.ifft(N*shift_grid*f).real for f in (z,1j*k*u,u))
            f_E=.5*float(np.trapezoid((pr*pr+dx*dx+scalar_m**2*ux*ux)[mask],dx=space))
            f_P=-float(np.trapezoid((pr*dx)[mask],dx=space))
        em=float(kcom.sum()+eosc.sum()+coupling_e)
        p_s=float(support.sum())
        values=(t,eosc[0],eosc[1],kcom[0],kcom[1],el,coupling_e,el+em,
                f_E+em,Eout,Eout_pos,Pout,p[0],p[1],pl,p_s,float(p.sum()+pl+p_s),
                float(p.sum()+f_P+p_s),x[0],x[1],f_E)
        for name,val in zip(flags,values): H[name].append(float(val))
    diagnostic(0.)
    each=max(1,round(.08/dt))
    for i in range(nt):
        force(.5*dt)
        xo=cy*y+sy/Om*v
        vo=cy*v-sy*Om*y
        y[:]=xo;v[:]=vo
        u1=cos*u+sin/w*z
        z1=cos*z-sin*w*u
        u[:]=u1;z[:]=z1
        if not fixed: x+=dt*p/mass
        force(.5*dt)
        if boundary_samples: eval_surface(dt)
        if (i+1)%each==0 or i+1==nt:
            diagnostic((i+1)*dt)
    er=np.max(abs(np.array(H['H_global'])-e0))
    pr=np.max(abs(np.array(H['p_total'])))
    er_in=np.max(abs(np.array(H['H_inside_window'])+H['net_escaped_energy']-e0)) if boundary_samples else None
    pr_in=np.max(abs(np.array(H['p_inside_window'])+H['net_escaped_momentum'])) if boundary_samples else None
    f={k:a[-1] for k,a in H.items()}
    max_y=int(np.argmax(H['E_ordinary_internal']))
    delta=f['E_ordinary_internal']+f['E_ordinary_COM']
    assert er<1.5e-3 and pr<2e-11,(er,pr)
    return dict(length=L,nx=N,dx=space,dt=dt,end=end,fixed=fixed,
                scalar_mass=scalar_m,source_gaussian_width=smearing,COM_masses=mass.tolist(),
                internal_oscillator_frequencies=Om.tolist(),source_slopes=g.tolist(),
                positions_initial=list(positions),control_half_width=window,
                prepared_mana_oscillator_energy=float(input_preparation),
                external_work_and_momentum_during_run=0.,
                static_reduced_stiffness_eigenvalues_initial=np.linalg.eigvalsh(schur).tolist(),
                lower_stiffness_eigenvalue_all_separations=minimum_any_separation,
                max_global_energy_error=float(er),max_global_momentum_error=float(pr),
                max_window_energy_flux_error=float(er_in) if er_in is not None else None,
                max_window_momentum_flux_error=float(pr_in) if pr_in is not None else None,
                ordinary_peak_internal_energy=H['E_ordinary_internal'][max_y],
                ordinary_peak_internal_time=H['time'][max_y],
                ordinary_final_internal_increase=f['E_ordinary_internal'],
                ordinary_final_COM_increase=f['E_ordinary_COM'],
                ordinary_final_total_increase=delta,
                final_balance=f,trace=H)


def central_impulse_controls(anchor):
    """3D weak central scalar exchange: exact energy/recoil from stored potential.

    Released initial dressed potential, not a preparation-free source of energy.
    Charged-channel binding or short-range EFT extrapolation are not used.
    """
    qm=np.asarray(anchor['Q_mana_g'])
    qo=np.asarray(anchor['Q_ordinary_H'])
    ms=np.asarray(anchor['scalar_mass_eV'])
    mM=anchor['M_mana_eV']; mO=anchor['M_H_eV']
    # Opposite derivative signs are supported formulaically, but the supplied
    # anchor with both positive charges is attractive and starts falling inward.
    r0=1./ms[0]
    ratio=.65
    rf=ratio*r0
    mu=mM*mO/(mM+mO)
    def U(r): return -float(np.sum(qm*qo*np.exp(-ms*r)))/(4*np.pi*r)
    def F_on_mana(r): return -float(np.sum(qm*qo*np.exp(-ms*r)*(1.+ms*r)))/(4*np.pi*r*r)
    # Scale x=r/r0 and t by sqrt(mu r0²/|U0|) to avoid cancellation of tiny eV forces.
    Escale=abs(U(r0))
    if Escale==0 or F_on_mana(r0)>=0: raise ValueError('inward anchor condition failed')
    ts=np.sqrt(mu*r0*r0/Escale)
    Rf=[]
    def run(n):
        # Integrate to a precomputed exact transit time, compare radius and recoil.
        from scipy.integrate import quad
        hi=np.sqrt(1-ratio)
        dimtime=quad(lambda z:2*z/np.sqrt(max(1e-300,2.*(U(r0)-U(r0*(1-z*z)))/Escale)),0,hi,
                     epsabs=2e-11,epsrel=2e-11)[0]
        dt=dimtime/n
        R=1.; P=0.
        eU=U(r0)/Escale; maxdrift=0.
        for _ in range(n):
            P+=.5*dt*r0*F_on_mana(r0*R)/Escale
            R+=dt*P
            P+=.5*dt*r0*F_on_mana(r0*R)/Escale
            maxdrift=max(maxdrift,abs(.5*P*P+U(r0*R)/Escale-eU))
        pp=P*np.sqrt(mu*Escale)
        return dict(steps=n,physical_transit_time_s=dimtime*ts*anchor['hbar_eV_s'],
                    r_final_over_r_initial=R,r_final_abs_error=abs(R-ratio),
                    p_mana_eV=pp,p_ordinary_eV=-pp,
                    ordinary_COM_kinetic_energy_eV=pp*pp/(2*mO),
                    mana_COM_kinetic_energy_eV=pp*pp/(2*mM),max_energy_error_relative=maxdrift)
    for n in (256,512,2048): Rf.append(run(n))
    dU=U(r0)-U(rf)
    exact_p=np.sqrt(2*mu*dU)
    eO=exact_p**2/(2*mO); eM=exact_p**2/(2*mM)
    np.testing.assert_allclose(Rf[-1]['ordinary_COM_kinetic_energy_eV'],eO,rtol=1e-6)
    return dict(shell='3D quasistatic two-center release, both COMs free, internal ground states fixed; no exterior support or propagating radiation',
                non_retarded_reason='relative recoil speeds tiny compared with 1; size and velocity suppress multipoles',
                caveat='Energy originates in initially prepared attractive potential (negative potential energy decreases further); no mana internal energy release, collection, trapping or efficiency inferred.',
                r_initial_eV_inverse=r0,r_final_eV_inverse=rf,r_initial_m=r0*anchor['hbarc_eV_m'],
                U_initial_eV=U(r0),U_final_eV=U(rf),released_potential_energy_eV=dU,
                with_free_COM_exact_E_ordinary_eV=eO,with_free_COM_exact_E_mana_eV=eM,
                exact_momentum_abs_eV=exact_p,physical_P_mana_and_ordinary_opposite=True,
                relative_velocity_final=exact_p/mu,step_refinements=Rf)


def physical_anchor(path=ROOT/'emergent_properties/stage5_state_sources.json'):
    a=json.loads(path.read_text())
    rows=[q for q in a['cases'] if q['candidate']=='II_rank2_eta_1' and q['mass_by_species']==[1.,1.,1.]]
    s=np.array(rows[0]['three_level']['scalar_source_matrices'])
    me=510998.95; mp=938272088.16; al=1/137.035999177
    E0=me*al**2
    F=1e12
    hydrogen_gap=-(me*mp/(me+mp))*al**2/2
    ma_g=E0*s[:,0,0]/F
    # Matched hydrogen anchor from Stage VI Study B (threshold-calibrated QCD).
    H_mass=938783073.5117128
    H_dlog=np.asarray([.139265172,.924095005])
    H_charge=H_mass*H_dlog/F
    B=-hydrogen_gap
    dM_proton=(H_charge+2*B*np.array([1.,.2])/F)/(1-B*me/(mp*(mp+me)))
    dH_binding=H_charge-dM_proton
    status='leading η=1 Stage V source; tiny c² Coulomb correction not included (rerun after radiation)'
    M_mana=3*me+E0*rows[0]['three_level']['energies'][0]
    rad=path.parents[1]/'control/radiative_channels.json'
    if rad.exists():
        latest=json.loads(rad.read_text())['basis_ladder'][-1]
        if 'ground_scalar_charge_dimensionless' in latest:
            ma_g=np.asarray(latest['ground_scalar_charge_dimensionless'])
            M_mana=float(latest['ground_total_mass_eV'])
            status='c=.01 mixed gauge Gram and physical scalar slope mapping from Stage VI radiation Ritz'
    return dict(scope='equal masses me, eta=1, alpha1=alpha_EM, scalar canonical K=I, common slopes. '+status,
                me_eV=me,mp_eV=mp,alpha_EM=al,Eunit_m0_alpha2_eV=E0,
                scalar_mass_eV=[1e-6,3e-6],inverse_TeV=1e-12,
                dln_Z_mana_times_TeV=[[1.,0.],[0.,1.]],dln_alpha_times_TeV=[1.,.2],dln_Lambda_times_TeV=[.15,1.],
                Q_mana_g=ma_g.tolist(),Q_H_from_proton_rest=dM_proton.tolist(),Q_H_from_binding=dH_binding.tolist(),
                Q_ordinary_H=H_charge.tolist(),
                dln_Hmass_times_TeV=H_dlog.tolist(),
                M_mana_eV=M_mana,M_H_eV=H_mass,
                c_mixing_aligned_A=.01,hbar_eV_s=6.582119569e-16,hbarc_eV_m=1.973269804e-7)


def _thin(r,stride=3):
    z=dict(r)
    z['trace']={k:(v[::stride]+([v[-1]] if (len(v)-1)%stride else [])) for k,v in r['trace'].items()}
    return z


def figures(rows, target):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a,b=rows
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    t=a['trace']['time']
    for key,lab in (('E_mana_internal','Mana internal'),('E_ordinary_internal','Ordinary internal'),
                    ('E_field_global','Field (global)'),('E_interaction','Interaction'),('net_escaped_energy','Escaped window')):
        ax[0].plot(t,a['trace'][key],label=lab)
    ax[1].semilogy(t,np.maximum(1e-14,a['trace']['E_ordinary_COM']),label='Receiver COM kinetic')
    ax[1].semilogy(t,np.maximum(1e-14,np.abs(a['trace']['p_ordinary'])),label='Receiver |p|')
    ax[1].semilogy(b['trace']['time'],np.maximum(1e-14,np.abs(b['trace']['p_support'])),label='Fixed support |impulse|')
    for aa in ax:
        aa.set(xlabel='Time (dimensionless)');aa.grid(alpha=.3);aa.legend(fontsize=8)
    ax[0].set(ylabel='Energy (dimensionless)',title='Reciprocal scalar field and free COMs')
    ax[1].set(ylabel='Log scale (dimensionless)',title='Recoil and fixed-location control')
    fig.tight_layout(); target.parent.mkdir(exist_ok=True,parents=True);fig.savefig(target,dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=CONTROL);p.add_argument('--figures',type=Path,default=FIG)
    a=p.parse_args()
    baseline=kg_run(dt=.02,nx=512)
    t1=kg_run(dt=.01,nx=512);t2=kg_run(dt=.005,nx=512)
    x0=kg_run(dt=.01,nx=256);x1=kg_run(dt=.01,nx=1024)
    b=kg_run(dt=.01,length=192.,nx=768)
    fixed=kg_run(dt=.01,nx=512,fixed=True)
    no=kg_run(dt=.01,nx=512,coupling=(.55,0.))
    assert no['ordinary_final_total_increase']<1e-18
    assert t2['ordinary_final_total_increase']>5e-4
    assert max(abs(r['ordinary_final_total_increase']-t2['ordinary_final_total_increase']) for r in (t1,x1,b))<2e-4
    pa=physical_anchor()
    central=central_impulse_controls(pa)
    emit(a.output/'coupled_dynamics.json',dict(
        benchmark_scope='Dimensionless reciprocal Gaussian-smeared oscillator/COM model in one periodic dimension, not matched to the tiny physical scalar portal. No imposed drive after preparation. No physical quantum transitions, continuum spectrum, CG pseudostate extensions, or efficiencies inferred.',
        translation_window='Wave region does not return to the receivers within propagation time L−separation; larger box checks. Gaussian tails are not exactly compact. Test center-to-center signals are causal to that truncation/tail tolerance.',
        field_equations='H_int=sum g_i y_i convolution(phi)(X_i); field source -sum g_i y_i f(x-X_i); COM force -g_i y_i grad Phi; oscillator force -g_i Phi.',
        integrator='Symmetric half interaction kick, exact free-field spectral and detector harmonic flow plus COM drift, half interaction kick.',
        baseline=_thin(baseline),time_refinement=[_thin(t1),_thin(t2)],grid_refinement=[_thin(x0),_thin(x1)],
        box_refinement=_thin(b),fixed_support=_thin(fixed),zero_receiver_coupling=_thin(no)))
    emit(a.output/'recoil_and_momentum.json',dict(
         dimensionless_free=dict(final=t2['final_balance'],global_error=t2['max_global_momentum_error'],window_flux_error=t2['max_window_momentum_flux_error']),
         dimensionless_fixed=dict(final=fixed['final_balance'],global_error=fixed['max_global_momentum_error'],window_flux_error=fixed['max_window_momentum_flux_error'],
                                  note='Momentum delivered to fixed supports is included; their velocities and work are zero.'),
         physical_anchor=pa,physical_3D_release=central))
    emit(a.output/'energy_transfer.json',dict(
         definition='Net flux counts crossing the diagnostic window, not energy lost from the global periodic Hamiltonian. Preparation = initial energy stored only in mana oscillator. Positive instantaneous receiver energy increase is not irreversible and not net generated energy.',
         convergence_runs=[{k:v for k,v in r.items() if k!='trace'} for r in (baseline,t1,t2,x0,x1,b,fixed,no)],
         source_and_work=dict(E_input_mana_only=t2['prepared_mana_oscillator_energy'],
                              subsequent_external_work=0.,E_ordinary_final_total=t2['ordinary_final_total_increase'],
                              E_ordinary_max_internal=t2['ordinary_peak_internal_energy'],
                              final_partition=t2['final_balance']),
         physical_3D_release=central))
    figures((t2,fixed),a.figures/'stage6_dynamics_transfer.png')
    print('Receiver final, peak:',t2['ordinary_final_total_increase'],t2['ordinary_peak_internal_energy'],
          'H/P errors:',t2['max_global_energy_error'],t2['max_global_momentum_error'],
          'Window balance:',t2['max_window_energy_flux_error'],t2['max_window_momentum_flux_error'],
          'weak-anchor transfer in eV',central['with_free_COM_exact_E_ordinary_eV'],flush=True)

if __name__=='__main__':
    main()
