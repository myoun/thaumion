"""Stage VI/C-1 restricted odd-state response with a frozen common carrier."""
from __future__ import annotations
import argparse
from fractions import Fraction
from pathlib import Path
import numpy as np
from .stage4_control import basis_bank
from .stage5_sources import data_stages
from .stage5_mixed import calibrated_portal
from .stage6_dynamics import emit,physical_anchor,CONTROL
from .stage6_dynamics_radiation import scalar_mapping


def star_prop(energy,d,omega,amp,T,dt):
    """Strang split energy and exact rank-one coupling g ↔ span(d)."""
    n=round(T/dt); dt=T/n
    a0=1.+0j; ap=np.zeros(len(d),dtype=complex)
    X=np.exp(-.5j*dt*energy); length=np.linalg.norm(d)
    direction=d/length if length else d
    max_norm=0.
    for j in range(n):
        t=(j+.5)*dt
        f=amp*np.sin(np.pi*t/T)**2*np.cos(omega*t)
        phi=dt*f*length
        ap*=X
        bright=direction@ap
        c=np.cos(phi); s=np.sin(phi)
        ap+=direction*((c-1)*bright-1j*s*a0)
        a0=c*a0-1j*s*bright
        ap*=X
        max_norm=max(max_norm,abs(abs(a0)**2+np.vdot(ap,ap).real-1.))
    assert max_norm<2e-11
    return abs(a0)**2,np.abs(ap)**2,max_norm


def run():
    label='II_rank2_eta_1'; eta=1.
    W,j=calibrated_portal(eta,Fraction(1,100))
    eps=j['epsilon_vector'][0]
    Q=np.asarray(j['bare_current_matrix_dimensionless'])[2:,1:]
    Q[:,0]/=np.sqrt(1-eps**2)
    np.testing.assert_allclose(Q@Q.T,np.asarray(W,dtype=float)[2:,2:],atol=2e-13)
    ba=basis_bank(label,eta,80,329)
    full=data_stages(ba,(1.,1.,1.),Q)
    En=full['energies']-full['energies'][0]
    T=72.
    amp=[2*np.pi/(abs(full['dip'][i,0,i+1])*T) for i in (0,1)]
    cases=[]
    for n in (48,80):
        b=data_stages(ba[:2*n],(1.,1.,1.),Q)
        eg=b['energies'][0]
        energy=b['odd_energies']-eg
        draw=b['odd_d'][0]
        ids=b['selected_indices'][:2]
        for channel in (0,1):
            for cut in (None,4.,9.,13.):
                pick=np.sort(np.array(ids)) if cut is None else np.flatnonzero(energy<cut)
                if not (set(ids)<=set(pick)):
                    raise RuntimeError('target truncated')
                target=int(np.where(pick==ids[channel])[0][0])
                for dt in (.035,.0175):
                    ground,pop,norm=star_prop(energy[pick],draw[pick,channel],En[channel+1],amp[channel],T,dt)
                    row=dict(stage80_reference_carrier=En[channel+1],stage80_reference_amplitude=amp[channel],
                             basis_form_pairs=n,odd_cut=cut,odd_state_count=len(pick),drive_channel=channel,
                             time_step_target=dt,target_population=float(pop[target]),
                             wrong_bright_population=float(pop[int(np.where(pick==ids[1-channel])[0][0])]),
                             ground_population=float(ground),
                             above_threshold_odd_pseudostate_population=float(pop[energy[pick]>b['threshold']-eg].sum()),
                             final_internal_energy_EOL=float(energy[pick]@pop),max_norm_error=norm)
                    cases.append(row)
    # Bound the uniform scalar perturbation of projected dynamics at the same
    # test distance from a single ground-state ABC; no finite-precision fake
    # difference is manufactured at the tiny physical coupling.
    p=physical_anchor()
    m=np.array(p['scalar_mass_eV']); R=1/m[0]
    coeff=np.asarray(p['Q_mana_g'])
    phi=-coeff*np.exp(-m*R)/(4*np.pi*R)
    z,_=scalar_mapping(eps,p['dln_alpha_times_TeV'],p['dln_Z_mana_times_TeV'])
    theta=z@(phi*1e-12)
    ids=np.flatnonzero((full['odd_energies']-full['energies'][0])<13.)
    U=full['full_odd_coeff'][:,ids]
    mat=np.stack([U.T@vv@U for vv in full['vp']])
    err=T*sum(abs(theta[i])*max(abs(full['V'][i,0,0]),float(np.linalg.norm(mat[i],ord=2))) for i in range(2))
    return dict(
        physical_anchor='same eta=1, equal me, c=.01 Gram, alpha_EM and two scalar masses/slopes; carrier/amplitude fixed against largest no-scalar Ritz basis for each driven mode, never retuned per smaller basis/cut.',
        model='One even ground plus enlarged L=1,m=0 odd Ritz pseudostates, not a full higher-L/even spectrum. Single classical sin² envelope carrier, no reciprocity here; see coupled_dynamics.json for reciprocal field and COM accounting.',
        limitations='No continuum outgoing asymptotics, omitted s/d excitations and multi-quantum ionization, no enhanced ordinary H internal basis; P values are restricted-space diagnostics not calibrated fidelity. A physical α/Λ response is not real ordinary excitation.',
        cases=cases,
        physical_uniform_scalar_bound=dict(
            separation_m=R*p['hbarc_eV_m'],one_ground_ABC_phi_eV=phi.tolist(),
            effective_uniform_delta_lnZ_dark=theta.tolist(),
            Duhamel_state_norm_difference_upper_in_restricted_odd_cut13=float(err),
            probability_change_bound=min(1.,float(2*err)),
            reason='Finite projected basis operator norms and Duhamel unitary estimate at prescribed uniform static background. Formal bound here; no numerical population difference asserted.')),cases

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=CONTROL/'stage6_restricted_levels.json')
    a=p.parse_args(); x,c=run(); emit(a.output,x)
    for s in c:
        if s['basis_form_pairs']==80 and s['time_step_target']==.0175 and s['odd_cut'] in (None,13.):
            print(s)

if __name__=='__main__':
    main()
