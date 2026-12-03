"""Stage V/C-5: controlled continuum→bound matrix elements and capture gate.

Benchmark channels are not Stage V mixed rates. Yukawa potential and emission
operators are standard two-body probes; no extra potential is added to mixed systems.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp, simpson
from scipy.linalg import eigh_tridiagonal
from scipy.special import spherical_jn, spherical_yn
import mpmath as mp


def recoil(available_before_emission, final_rest_mass, emitted_mass=0.):
    """CM two-body phase space. Δ = sqrt(s)-M_f; use cancellation-safe factors."""
    q=float(available_before_emission); b=float(final_rest_mass); m=float(emitted_mass)
    if b<=0. or m<0. or b+q<=0.:
        raise ValueError("Invalid masses or center-of-mass energy")
    if q<m:
        return dict(open=False,threshold_equal=False,momentum=0.,emitted_energy=None,final_kinetic=None)
    root=b+q
    p=math.sqrt((q-m)*(q+m)*(2*b+q+m)*(2*b+q-m))/(2*root)
    ef=math.hypot(b,p); omega=math.hypot(m,p)
    tf=p*p/(ef+b)
    return dict(open=q>m,threshold_equal=q==m,momentum=p,emitted_energy=omega,final_kinetic=tf,
                closure_residual=(tf+omega-q))


def kinetic_threshold_mediator(emitted_mass,binding):
    """Minimum CM energy above incident rest masses (threshold has zero rate)."""
    return max(0.,float(emitted_mass)-float(binding))


def coulomb_e1_analytic(k, kappa=1.):
    """δ(k)-normalized continuum p-wave length-gauge matrix to Coulomb 1s.

    u_1s=2κ^(3/2) r exp(-κr), u_k1=sqrt(2/π)F_1(-κ/k,kr).
    Laplace transform of the Kummer representation gives the expression below.
    """
    with mp.workdps(35):
        k=mp.mpf(k); kap=mp.mpf(kappa)
        eta=-kap/k
        c1=mp.exp(-mp.pi*eta/2)*abs(mp.gamma(2+1j*eta))/3
        pref=2*kap**1.5*mp.sqrt(2/mp.pi)*c1*k*k*mp.gamma(5)/(kap+1j*k)**5
        value=pref*mp.hyp2f1(2-1j*eta,5,4,2j*k/(kap+1j*k))
        assert abs(value.imag)<mp.mpf("1e-28")*max(1,abs(value.real))
        return float(value.real)


def coulomb_e1_quadrature(k, kappa=1., rmax=50.):
    """Independent numerical solution normalized to F_1 at a reference radius."""
    r0=3e-6/kappa
    eta=-kappa/k
    # Smooth r^(l+1) regular branch, multiplied by constant r0^-1.
    l=1; cusp=-kappa/(l+1)
    def rhs(r, y):
        return (y[1],(l*(l+1)/(r*r)-2*kappa/r-k*k)*y[0])
    sol=solve_ivp(rhs,(r0,rmax/kappa),(r0*(1+cusp*r0),2+3*cusp*r0),
                  rtol=2e-11,atol=1e-10,max_step=.09/kappa,dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    with mp.workdps(30):
        rm=.8/kappa
        target=float(mp.coulombf(l,eta,k*rm))
    c=target/sol.sol(rm)[0]
    r=np.linspace(r0,rmax/kappa,5001)
    u=np.sqrt(2/np.pi)*c*sol.sol(r)[0]
    b=2*kappa**1.5*r*np.exp(-kappa*r)
    return float(simpson(u*b*r,x=r))


def hydrogenic_photoionization_scaled(k,I):
    """s-averaged E1 inverse process in units alpha a_B^2 (charge magnitude one)."""
    return (2*np.pi**2/3)*(1+k*k)*I*I/k


def hydrogenic_stobbe_scaled(k):
    return (512*np.pi**2/3)*np.exp(-4*np.arctan(k)/k)/((1+k*k)**4*(-np.expm1(-2*np.pi/k)))


def coulomb_benchmark():
    cases=[]
    for k in (.1,.25,.5,1.,2.):
        exact=coulomb_e1_analytic(k)
        numeric=coulomb_e1_quadrature(k)
        err=abs(numeric/exact-1.)
        assert err<5e-8,(k,exact,numeric,err)
        pi=hydrogenic_photoionization_scaled(k,numeric)
        assert abs(pi/hydrogenic_stobbe_scaled(k)-1.)<1e-8
        # Detailed balance: g_bound*g_photon/(g_1*g_2)=2 for the spinless
        # opposite-charge benchmark. Photon momentum neglects recoil at O(alpha²).
        rec=pi*.5*(1+k*k)**2/(k*k)
        cases.append(dict(k_over_kappa=k,Ekin_over_ground_binding=k*k,
                          photon_energy_no_recoil_over_binding=1+k*k,
                          radial_matrix_delta_k_analytic=exact,radial_matrix_delta_k_integrated=numeric,
                          relative_error=err,
                          energy_normalized_strength_2mu_units=exact*exact/(2*k),
                          photoionization_cross_section_over_alpha_aB_squared=float(pi),
                          recombination_to_1s_cross_section_over_alpha_cubed_aB_squared=float(rec)))
    return dict(
        hamiltonian="dimensionless attractive Coulomb -d²/dr² + l(l+1)/r² - 2/r; 1s E=-1",
        matrix="I=integral u_1s(r) r u_k,l=1(r) dr, momentum-delta normalized continuum; radial part only",
        normalization="I_E=I_k/sqrt(dE/dk), dE/dk=2k in these units",
        validation="analytic Kummer/Laplace versus independently integrated regular Coulomb radial wave normalized by F_1; photoionization also checked against algebraic Stobbe form",
        cross_section_scope="Physical two-body spinless charges ±e, a_B=1/(μ alpha), nonrelativistic E1 recombination into 1s only. No plasma, stimulated term, spin/polarization preparation, or excited-state cascade. This is hydrogenic validation and not a mixed-system cross section.",
        detailed_balance="sigma_rec/sigma_pi=2(omega/k_phys)^2 (two photon polarizations; spinless other particles, same channel). In scaling units omega/k_phys=alpha(1+ktilde^2)/(2ktilde); recoil neglected in this cross section benchmark.",
        photoionization_threshold_over_alpha_aB_squared=float((512*np.pi**2/3)*np.exp(-4)),
        angular="For a normalized photon polarization, sum_m |<1m|epsilon·rhat|00>|²=1/3; σ_pi=4π²α ω |I_E|²/3.",
        cases=cases)


def _potential(r, strength, ell):
    return ell*(ell+1)/(r*r)-strength*np.exp(-r)/r


@lru_cache(maxsize=None)
def bound_radial(strength, ell, box, h):
    n=round(box/h)
    h=box/n
    r=h*np.arange(1,n)
    q=2/(h*h)+_potential(r,strength,ell)
    off=np.full(len(r)-1,-1/(h*h))
    E,V=eigh_tridiagonal(q,off,select="i",select_range=(0,0),check_finite=False)
    u=V[:,0]/np.sqrt(h)
    u*=np.sign(u[np.argmax(abs(u))])
    return r,float(E.item()),u


def continuum_solve(strength,ell,k,r_eval,rm,rtol,step):
    r0=2e-6
    cusp=-strength/(2*(ell+1))
    # r0^-ell is an arbitrary normalization to keep the IVP above absolute tolerance.
    def rhs(r,y):
        return (y[1],(_potential(r,strength,ell)-k*k)*y[0])
    sol=solve_ivp(rhs,(r0,max(float(r_eval[-1]),rm+5)),
                  (r0*(1+cusp*r0),ell+1+(ell+2)*cusp*r0),
                  dense_output=True,rtol=rtol,atol=rtol/5,max_step=step)
    if not sol.success:
        raise RuntimeError(sol.message)
    def match(r):
        x=k*r
        j=spherical_jn(ell,x); n=spherical_yn(ell,x)
        jd=spherical_jn(ell,x,True); nd=spherical_yn(ell,x,True)
        basis=np.array([[x*j,x*n],[k*(j+x*jd),k*(n+x*nd)]])
        wn=float(np.linalg.det(basis)/k)
        coeff=np.linalg.solve(basis,sol.sol(r))
        phase=np.arctan2(-coeff[1],coeff[0])
        amp=float(np.linalg.norm(coeff))
        assert abs(wn-1.)<3e-13
        return phase,amp,wn
    phase,amp,wn=match(rm)
    other,A,wn2=match(rm+5)
    v=sol.sol(r_eval)[0]*np.sqrt(2/np.pi)/amp
    err=float(abs(np.exp(2j*phase)-np.exp(2j*other)))
    return v,dict(phase_shift_rad=float(phase),phase_match_shift_S=err,
                  amplitude_match_shift_relative=abs(A/amp-1.),asymptotic_Wronskian_over_k=wn)


def _j0_minus_one(x):
    y=np.sinc(x/np.pi)-1.
    small=np.abs(x)<.06
    x2=x[small]**2
    y[small]=x2*(-1./6+x2*(1./120+x2*(-1./5040+x2/362880.)))
    return y


def yukawa_case(strength,k,h,box,rtol,step):
    # Units mediator m_Y=1, constituent masses 50 m_Y each -> μ/m_Y=25.
    # Thus E_unit = m_Y²/(2μ)=.02 m_Y, and α_Y=lambda/50.
    r,E,u=bound_radial(strength,0,box,h)
    if E>=0:
        raise ValueError("No negative s-state in this numerical box")
    w0,sc0=continuum_solve(strength,0,k,r,min(box*.7,46.),rtol,step)
    w1,sc1=continuum_solve(strength,1,k,r,min(box*.7,46.),rtol,step)
    M_particle=50.
    EUnit=1/50
    Mfinal=2*M_particle+E*EUnit
    q0=(k*k-E)*EUnit
    massless=recoil(q0,Mfinal,0.)
    same_carrier=recoil(q0,Mfinal,1.)
    photon_q=massless['momentum']
    # In plane-wave e^{i q⋅r_i}, multipole radial factors for equal masses
    # are g1 j_L(qr/2)+(-1)^L g2 j_L(qr/2).
    # Unit source coefficients 1,1 or 1,0 are operator probes, not portal fits.
    z=photon_q*r*.5
    identity=float(simpson(u*w0,x=r))
    op0=2*_j0_minus_one(z)
    mono=float(simpson(u*w0*op0,x=r))
    dip=float(simpson(u*w1*spherical_jn(1,z),x=r))
    dip_equal=float(simpson(u*w1*(spherical_jn(1,z)-spherical_jn(1,z)),x=r))
    e1=float(simpson(u*w1*r,x=r))
    # [H,[H,x_i]]=2 partial_i V for our dimensionless H=-laplacian+V;
    # the angular factor is the same as for x_i on central s/p states.
    vprime=strength*np.exp(-r)*(1/r+1/(r*r))
    accel=2*float(simpson(u*w1*vprime,x=r))/(k*k-E)**2
    e1_finite_velocity_parameter=photon_q*float(np.sqrt(simpson(r*r*u*u,x=r)))
    return dict(box=box,grid_step=h,E_bound_in_E_unit=E,
                binding_in_mediator_mass=-E*EUnit,
                bound_rms=float(np.sqrt(simpson(r*r*u*u,x=r))),
                bound_probability_near_box_edge=float(simpson(u[r>.875*box]**2,x=r[r>.875*box])),
                normalized_bound_integral=float(simpson(u*u,x=r)),
                matching={"s":sc0,"p":sc1},
                bound_continuum_s_identity_overlap=identity,
                E1_radial_delta_k=e1,
                E1_radial_acceleration_check_delta_k=accel,
                E1_radial_energy_normalized=e1/np.sqrt(2*k),
                scalar_monopole_equal_couplings_yield_operator_matrix=mono,
                scalar_dipole_one_sided_coupling_operator_matrix=dip,
                scalar_dipole_equal_couplings_operator_matrix=dip_equal,
                scalar_dipole_asymptotic_small_q=e1*photon_q/6,
                long_wavelength_parameter_q_R=e1_finite_velocity_parameter,
                kinematics=dict(available_in_mediator_mass=q0,final_mass_in_mediator_mass=Mfinal,
                                massless=massless,same_mass_mediator=same_carrier))


def yukawa_benchmark(stage4_path):
    strengths=(2.,2.7,4.)
    momenta=(.22,.50,1.,2.)
    data=[]
    for lam in strengths:
        for k in momenta:
            opts=[(.021,55.,7e-9,.11),(.0105,75.,3e-10,.08),(.00525,95.,5e-11,.058),(.002625,115.,2e-11,.058)]
            rows=[yukawa_case(lam,k,*opt) for opt in opts]
            f,p=rows[-1],rows[-2]
            err=abs(f['E1_radial_delta_k']-p['E1_radial_delta_k'])/max(1e-12,abs(f['E1_radial_delta_k']))
            err_m=abs(f['scalar_monopole_equal_couplings_yield_operator_matrix']-
                      p['scalar_monopole_equal_couplings_yield_operator_matrix'])/max(
                          1e-15,abs(f['scalar_monopole_equal_couplings_yield_operator_matrix']))
            assert err<.004 and err_m<.007,(lam,k,err,err_m)
            assert abs(f['bound_continuum_s_identity_overlap'])<1.2e-5
            assert abs(f['bound_continuum_s_identity_overlap']) < .31*abs(p['bound_continuum_s_identity_overlap'])+1e-8
            accel_error=abs(f['E1_radial_acceleration_check_delta_k']-f['E1_radial_delta_k'])/abs(f['E1_radial_delta_k'])
            assert accel_error<.0005,(lam,k,accel_error)
            assert f['scalar_dipole_equal_couplings_operator_matrix']==0
            assert all(a['matching']['s']['phase_match_shift_S']<2e-7 and
                       a['matching']['p']['phase_match_shift_S']<2e-7 for a in rows)
            assert f['kinematics']['massless']['open'] and not f['kinematics']['same_mass_mediator']['open']
            data.append(dict(lambda_y=lam,k_over_mediator=k,
                             potential_coupling_alpha_y=lam/50,
                             radial_E1_relative_refinement_error=err,
                             scalar_monopole_relative_refinement_error=err_m,
                             length_vs_acceleration_gauge_relative_error=accel_error,convergence=rows))
    threshold_reference=None
    if stage4_path.exists():
        s=json.loads(stage4_path.read_text())
        for v in s.values():
            if not isinstance(v,list):
                continue
            for a in v:
                if isinstance(a,dict) and a.get('profile')=='yukawa':
                    threshold_reference=a.get('threshold',[{}])[-1].get('lambda_zero_slope')
    return dict(
        H="T + l(l+1)/r² − λ exp(-r)/r, E_unit=m_Y²/(2μ), length_unit=1/m_Y; μ=25 m_Y",
        continuum="δ(k) normalization sqrt(2/pi)(cosδ jhat_l−sinδ yhat_l). Phase and amplitude compared at two matching radii.",
        operators=["E1 radial length-gauge r between bound s and incoming p; multiply only by physical effective electric dipole charge and angular factors in a specified channel.",
                   "Equal scalar charges at equal mass: L=0 operator 2[j0(qr/2)-1] after exact same-H orthogonality; L=1 cancels identically.",
                   "Unequal scalar couplings hypothetically (1,0): L=1 operator j1(qr/2); displayed as a unit-source radial form factor, not an emission rate."],
        scalar_charge_policy="The scalar operator momenta shown use a hypothetical zero-mass emitted field; emission of the same massive Yukawa carrier is kinematically shut in these examples. No benchmark physical portal charges assumed.",
        no_bound_rigorous_sufficient_lambda_at_most=1.,
        stage4_numerical_zero_energy_threshold=threshold_reference,
        binding_exists_variational_sufficient_lambda_greater_than=2.,
        bound_threshold_explanation="Bargmann s bound N0 < λ; no s bound for λ≤1, hence no higher-l bound. Hydrogenic exponential Rayleigh quotient β²−4λβ³/(2β+1)² is negative for λ>2 by choosing β=1/2. Numerical radial eigenvalues used in between, not a rigorous bound proof.",
        cases=data)


def entrance_dipole_diagnostic(case,parts):
    """Rigid relative electric dipole vector in uncanonicalized current space."""
    if len(parts)!=2 or not all(k in case for k in ('gauge','masses')):
        return None
    source=case['gauge']
    if not all(k in source for k in ('bare_current_matrix_dimensionless','K')):
        return None
    J=np.asarray(source['bare_current_matrix_dimensionless'])
    K=np.asarray(source['K'])
    masses=np.asarray(case['masses'])
    ix={k:i for i,k in enumerate('peABC')}
    try:
        ids=[[ix[c] for c in name] for name in parts]
    except KeyError:
        return None
    charges=[J[j].sum(axis=0) for j in ids]
    ms=[float(masses[j].sum()) for j in ids]
    d=(charges[0]*ms[1]-charges[1]*ms[0])/(ms[0]+ms[1])
    norm=max(0.,float(d@np.linalg.solve(K,d)))
    return dict(bare_cluster_currents=[q.tolist() for q in charges],
                cluster_nonrel_masses=ms,bare_relative_dipole_current=d.tolist(),
                invariant_relative_dipole_squared=norm,
                both_rigid_clusters_neutral=bool(max(np.max(np.abs(q)) for q in charges)<1e-11),
                warning='Point-composite diagnostic only, before transition wavefunctions and internal currents. Pure relative dipole vanishing is not absence of all radiation.')


def exact_mixed_dimers(mixed_data):
    """Actual free mixed charge pairs: analytic point-Coulomb capture, no composites."""
    from fractions import Fraction
    output=[]
    for case in mixed_data.get('cases',[]):
        gauge=case.get('gauge',{})
        if not all(x in gauge for x in ('K','bare_current_matrix_dimensionless','pair_coefficients_exact')):
            continue
        masses=np.asarray(case['masses'])
        J=np.asarray(gauge['bare_current_matrix_dimensionless'])
        K=np.asarray(gauge['K'])
        Kinv=np.linalg.inv(K)
        ordinary=J[0]
        ordinary_n=float(ordinary@Kinv@ordinary)
        for i in (0,1):
            for j in (2,3,4):
                coeff=float(Fraction(gauge['pair_coefficients_exact'][i][j]))
                if coeff>=0.:
                    continue
                g=-coeff
                mi,mj=masses[i],masses[j]
                mu=float(mi*mj/(mi+mj))
                d=(mj*J[i]-mi*J[j])/(mi+mj)
                dip=float(d@Kinv@d)
                visible=float((d@Kinv@ordinary)**2/ordinary_n)
                np.testing.assert_allclose((J@Kinv@J.T)[i,j],coeff,rtol=1e-10,atol=1e-12)
                assert dip>0 and -1e-12<visible<=dip+1e-12
                bind=mu*g*g/2
                vals=[]
                for k in (.25,1.,2.):
                    geom=float(hydrogenic_stobbe_scaled(k)*.5*(1+k*k)**2/(k*k)/(mu*mu))
                    vals.append(dict(
                       k_over_Bohr_momentum=k,E_collision_m0_alpha_EM_squared=k*k*bind,
                       available_energy_m0_alpha_EM_squared=(1+k*k)*bind,
                       inclusive_E1_capture_sigma_over_alpha_EM_cubed_a_ref_squared=geom*dip,
                       ordinary_aligned_E1_capture_sigma_over_alpha_EM_cubed_a_ref_squared=geom*visible,
                       orthogonal_vector_E1_capture_sigma_over_alpha_EM_cubed_a_ref_squared=geom*max(0.,dip-visible)))
                output.append(dict(
                    candidate=case.get('candidate'),mass_setup=case.get('mass_setup'),portal_c=case.get('portal_c'),
                    mana_to_ordinary_alpha_ratio=case.get('mana_to_ordinary_alpha_ratio'),pair='peABC'[i]+'peABC'[j],
                    masses_in_m0=[float(mi),float(mj)],reduced_mass_in_m0=mu,
                    attraction_alpha_bind_over_alpha_EM=g,
                    binding_in_m0_alpha_EM_squared=bind,
                    electric_dipole_squared_over_reference_charge_squared=dip,
                    ordinary_current_aligned_fraction=visible/dip,
                    points=vals))
    return dict(
        scope="Actual attractive point-Coulomb ordinary–mana two-body subchannels with exact model 1s, not H+ABC or any neutral composite capture.",
        formula="Use same Stobbe/Milne curve with Bohr momentum κ=μ α_bind and replace radiative alpha by α_EM d^T K^-1 d. Inclusive crosses sum all massless vectors. 'Ordinary aligned' projects onto the canonically normalized source of ordinary electric current; orthogonal components are reported separately.",
        units="a_ref=1/(m0 α_EM). Capture cross sections are divided by α_EM^3 a_ref². At fixed dimensionless k/κ, α_bind cancels from this cross section scale but sets both E_kin and binding. Do not take this as a fixed-physical-k zero-coupling limit.",
        assumptions="Leading spinless NR electric dipole, weak α_bind, on-shell massless gauge modes, no recoil correction to cross section (relative binding/rest-mass correction), no screening, no medium, isolated incoming free particles; Δl=1 for final 1s. Spectator spin degeneracies would require consistent averaging. No formation rate without incident distributions and densities.",
        count=len(output),cases=output)


def actual_channels(mixed_json):
    rules=[
        dict(channel="ordinary photon",massless=True,
             selection="E1 requires opposite total parity and ΔJ=0,±1 excluding 0↔0; in central spinless s final only incoming p contributes at leading E1. For two separated neutral composites static relative dipole q_eff=0; polarization and rearrangement may generate a matrix element. Neutrality neither proves nor rules out the full transition."),
        dict(channel="mana gauge quantum",massless=True,
             selection="Same massless-vector multipole rules, but use each canonically normalized physical mana current. An ABC has zero total charge, not zero internal dipole operator. Neutrality forbids using a long-range charge monopole as an inferred capture rate."),
        dict(channel="scalar quantum",massless=None,
             selection="Exact Δ>m_chi required for nonzero phase space. Use actual portal source multipoles; a constant identity has zero bound/continuum overlap. Opposite parity is not required for scalar L=0. Leading long-wavelength scalar dipole cancels when scalar charge-to-mass ratios match."),
        dict(channel="third particle or medium",massless=None,
             selection="Can carry away energy and momentum when a spectator or accessible medium excitation is present. Needs densities, phase space, and interaction form factors; none are inferred here.")
    ]
    result=dict(status='mixed spectrum not available',channel_rules=rules,cases=[],
                zero_portal_gate="Once complete cross decoupling is established, an ordinary–mana mixed localized bound state cannot arise from the factored relative continuum, and mixed capture is absent.",
                no_radiation_kinematics="An isolated incoming two-body channel cannot reach a lighter single on-shell bound composite without a second final degree of freedom: sqrt(s)>M_b when binding plus incident kinetic energy is positive.",
                capture_rates_available=False,
                capture_rate_scope='No natural composite or population formation rate is established. Exact isolated mixed dimer channels have model cross sections if the source spectrum is available.')
    if not mixed_json.is_file():
        return result
    z=json.loads(mixed_json.read_text())
    out=[]
    for a in z.get('cases',[]):
        for name,b in a.get('systems',{}).items():
            if not isinstance(b,dict):
                continue
            idx=b.get('indices')
            if idx is not None:
                if not (any(i in (0,1) for i in idx) and any(i>=2 for i in idx)):
                    continue
            elif not (any(i in name for i in 'pe') and any(i in name for i in 'ABC')):
                continue
            eu=b.get('energy_upper'); tl=b.get('threshold_lower'); tu=b.get('threshold_upper')
            if not all(isinstance(x,(int,float)) for x in (eu,tl,tu)):
                continue
            diagnostic=tu-eu
            decoupled=(b.get('zero_portal_exact_no_mixed_binding',False) or
                       (a.get('portal_c')==0 and a.get('scalar_portal_active',False) is False))
            strict=bool(b.get('strict_bound',False) and tl>eu and not decoupled)
            nominated=b.get('nominated_unmixed_threshold') or {}
            possible_Q_upper=None
            if not decoupled and isinstance(nominated.get('upper'),(int,float)) and isinstance(b.get('lower'),(int,float)):
                # E_f >= L_f, E_entrance <= U_entrance. This upper ceiling is
                # conditional on a physical final state, and on zero incident kinetic energy.
                possible_Q_upper=float(nominated['upper']-b['lower'])
            d=entrance_dipole_diagnostic(a,nominated.get('parts',[]))
            # A bound state below every threshold guarantees positive energy
            # release in any asymptotic entrance channel. This is not an upper
            # estimate of the release and need not identify the entrance geometry.
            outcome=('factorized_ordinary_mana_no_mixed_capture' if decoupled else
                     'certified_level_only_rate_unproven' if strict else
                     'mixed_bound_state_not_established')
            out.append(dict(
                candidate=a.get('candidate'), mass_setup=a.get('mass_setup'), portal_c=a.get('portal_c'),
                mana_to_ordinary_alpha_ratio=a.get('mana_to_ordinary_alpha_ratio'),
                system=name, status=outcome, strict_bound_or_upper_below_lower=strict,
                strict_release_lower_any_two_cluster_channel=(tl-eu) if strict and not decoupled else None,
                apparent_upper_minus_upper=diagnostic,
                apparent_upper_minus_upper_interpretation="not a capture Q value, not a binding bound",
                nominated_unmixed_entrance_parts=nominated.get('parts'),
                entrance_relative_dipole_diagnostic=d,
                conditional_zero_kinetic_release_upper_from_ground_lower=possible_Q_upper,
                conditional_upper_interpretation="If a mixed bound state exists, Q <= entrance upper - full system lower at zero collision energy. Add E_rel for a nonzero incident kinetic energy. Scalar mass >= this ceiling is closed at that collision energy. A positive ceiling does not prove an open channel.",
                absolute_emission_kinematic_Q=None, scalar_emission=None, rate=None))
    result.update(status='mixed spectra audited; no continuum overlap or mixed rate computed',
                  source_relative_to_portals=mixed_json.name,
                  energy_units=z.get('units','same energy units as input mixed spectrum'),
                  exact_decoupled_count=sum(x['status']=='factorized_ordinary_mana_no_mixed_capture' for x in out),
                  strict_mixed_bound_count=sum(x['strict_bound_or_upper_below_lower'] for x in out),
                  exact_free_mixed_dimer_capture=exact_mixed_dimers(z),
                  cases=out)
    return result


def _atomic_write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    temp.replace(p)


def figures(result,png):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a=result['controlled_yukawa']['cases']
    c=result['controlled_coulomb']['cases']
    fig,ax=plt.subplots(1,2,figsize=(10,4.2))
    ax[0].plot([z['k_over_kappa'] for z in c],[abs(z['radial_matrix_delta_k_integrated']) for z in c],
               'o-',label='Radial integration')
    ax[0].plot([z['k_over_kappa'] for z in c],[abs(z['radial_matrix_delta_k_analytic']) for z in c],
               '+',label='Analytic Coulomb 1s')
    for lam in sorted({row['lambda_y'] for row in a}):
        cs=sorted([z for z in a if z['lambda_y']==lam],key=lambda x:x['k_over_mediator'])
        ax[1].plot([z['k_over_mediator'] for z in cs],
                   [abs(z['convergence'][-1]['E1_radial_delta_k']) for z in cs],
                   'o-',label=f'lambda={lam:g}')
    ax[0].set(xlabel='k / kappa',ylabel='Abs. normalized radial dipole',title='Coulomb verification')
    ax[1].set(xlabel='k / m_Y',ylabel='Abs. normalized radial dipole',title='Two-body Yukawa E1 benchmark')
    for x in ax:
        x.grid(alpha=.25); x.legend(fontsize=8)
    fig.tight_layout(); png.parent.mkdir(parents=True,exist_ok=True); fig.savefig(png,dpi=165)
    plt.close(fig)


def main():
    a=argparse.ArgumentParser()
    root=Path('results/gauge_comparison')
    a.add_argument('--output',type=Path,default=root/'portals/stage5_capture.json')
    a.add_argument('--baseline',type=Path,default=root/'portals/ordinary_matter_binding.json')
    a.add_argument('--mixed',type=Path,default=root/'portals/stage5_mixed_summary.json')
    a.add_argument('--figure',type=Path,default=root/'figures/stage5_radial_capture.png')
    a.add_argument('--channels-only',action='store_true')
    cfg=a.parse_args()
    if cfg.channels_only:
        data=json.loads(cfg.output.read_text())
    else:
        data=dict(study='Stage V C-5; natural mixed capture requires a spectrum AND physical transition matrix elements',
                  controlled_coulomb=coulomb_benchmark(),
                  controlled_yukawa=yukawa_benchmark(cfg.baseline),
                  uncomputed=['actual mixed elastic scattering amplitudes','actual mixed continuum-to-bound operator',
                              'actual mixed absolute radiative cross sections/rates','medium-assisted stabilization','thermal dissociation'])
    data['actual_mixed_entrance_audit']=actual_channels(cfg.mixed)
    _atomic_write(cfg.output,data)
    if not cfg.channels_only: figures(data,cfg.figure)
    print('Coulomb cases:',len(data['controlled_coulomb']['cases']),
          'Yukawa cases:',len(data['controlled_yukawa']['cases']),
          'mixed channel rows:',len(data['actual_mixed_entrance_audit']['cases']))


if __name__=='__main__':
    main()
