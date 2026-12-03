"""Finite-source collective trapping and charged-growth audit for Stage VII B."""
from __future__ import annotations

import argparse
from fractions import Fraction as F
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

from .stage5_mixed import calibrated_portal

RES=Path('results/gauge_comparison')
PAR=RES/'parameter_space'
MAT=RES/'mixed_matter'
FIG=RES/'figures/stage7/collective_trapping.png'
HBARC=1.9732698044404107e-7
EV_KG=1.7826619216278975e-36
K_B=8.617333262145e-5
ALPHA=1/137.035999177
ME=510998.95069
MP=938272088.16
RHO=1000.
DETECTOR='also_ordinary_below_1pct_Newtonian'
WIDE='also_both_threshold_proxies'


def center_shape(x):
    x=np.asarray(x,dtype=float)
    small=x<.025
    out=-np.expm1(-x)-x*np.exp(-x)
    t=x*x*(.5-x/3+x*x/8-x**3/30+x**4/144-x**5/840)
    return np.where(small,t,out)


def moment_shape(x):
    x=np.asarray(x,dtype=float)
    t=x**3*(1/3-x/8+x*x/30-x**3/144+x**4/840)
    return np.where(x<.025,t,x*x/2-center_shape(x))


def yukawa_shape(r,R,range_m):
    """Dimensionless screened field from exactly uniform sphere, once per mode."""
    x=R/range_m
    y=np.asarray(r,dtype=float)/range_m
    # The clipped y avoids forming positive exponential for a growing exterior.
    yi=np.minimum(y,x)
    alp=np.divide(-np.expm1(-2*yi),2*yi,out=np.ones_like(yi),where=yi!=0)
    inside=1-(1+x)*np.exp(yi-x)*alp
    s=(1+x)*np.exp(-x)
    yi2=np.minimum(yi,.12)**2
    inside=np.where(yi<.12,center_shape(x)-s*yi2*(1/6+yi2/120+yi2**2/5040+yi2**3/362880),inside)
    yo=np.maximum(y,x)
    if x<.05:
        v=x**3*(1/3+x*x/30+x**4/840+x**6/45360)
        exterior=v*np.exp(-yo)/yo
    else:
        exterior=((x-1)*np.exp(x-yo)+(x+1)*np.exp(-x-yo))/(2*yo)
    return np.where(y<=x,inside,exterior)


class Sphere:
    def __init__(self,candidate,anchor,density=RHO):
        self.row=candidate
        self.rho=density
        self.H_mass=anchor['hydrogen_mass_eV']
        self.n=density/(self.H_mass*EV_KG)
        qH=np.asarray(anchor['H_ground_charge'])
        qABC=np.asarray(anchor['mana_ground_and_two_bright_charges'][0])
        refE=anchor['m0_eV']*anchor['alpha0']**2
        newE=candidate['m0_eV']*candidate['alpha0']**2
        self.qH=qH*candidate['W_ordinary_scale']
        self.qABC=qABC*candidate['W_mana_scale']*newE/refE
        # Leading common Stage VI c^0 mass/charge re-scaling; c tags are not
        # silently treated as separately simulated microscopic spectra.
        self.mABC=3*candidate['m0_eV']+(anchor['mana_rest_mass_eV']-3*anchor['m0_eV'])*newE/refE
        self.mphi=np.asarray(candidate['mphi_eV'])
        self.range=HBARC/self.mphi
        self.pref=self.qH*self.qABC*self.n*HBARC**3/self.mphi**2
        self.local_field_sat=self.qH*self.n*HBARC**3/self.mphi**2
        assert (self.pref>0).all()
    def mass(self,r):
        return 4*np.pi*r**3*self.rho/3
    def radius(self,kg):
        return (3*kg/(4*np.pi*self.rho))**(1/3)
    def mu(self,R):
        mhost=self.mass(R)/EV_KG
        return self.mABC/(1+self.mABC/mhost)
    def depth(self,R):
        return float(self.pref@center_shape(R/self.range))
    def potential(self,r,R):
        rr=np.asarray(r)
        return -sum(a*yukawa_shape(rr,R,L) for a,L in zip(self.pref,self.range))
    def bargmann(self,R):
        return float(2*self.mu(R)/HBARC**2 * ((self.pref*self.range**2)@moment_shape(R/self.range)))
    def sufficient_sine_upper(self,R):
        # u=sin(pi r/b) in r<b, zero outside; monotone attractive sphere
        # makes V(b) an upper bound on the support's potential.
        b=np.linspace(.16,.995,48)*R
        vv=HBARC**2*np.pi**2/(2*self.mu(R)*b*b)+self.potential(b,R)
        return float(np.min(vv))
    def radial_zero(self,R):
        L=max(R,max(self.range))
        # The last radius is at least 34 scalar ranges outside the material.
        # Use dimensionless x for conditioning, not meters or eV.
        mx=(R+34*max(self.range))/L
        coeff=2*self.mu(R)*L*L/HBARC**2
        rr=solve_ivp(lambda x,z:(z[1],coeff*float(self.potential(L*x,R))*z[0]),
                (0.,mx),[0.,1.],rtol=5e-10,atol=1e-12,max_step=.07,method='DOP853')
        assert rr.success
        u,d=rr.y[:,-1]
        z=rr.y[0]
        nodes=int(np.count_nonzero(np.signbit(z[1:])!=np.signbit(z[:-1])))
        if u*d<0:nodes+=1
        return float(d),nodes,float(mx*L)
    def crit_radii(self):
        lo=brentq(lambda q:self.bargmann(np.exp(q))-1,-30,30)
        hi=brentq(lambda q:self.sufficient_sine_upper(np.exp(q)),-30,30)
        rs=np.linspace(lo,hi,28)
        signs=[self.radial_zero(np.exp(r))[0] for r in rs]
        # First slope-zero crossing between a no-bound theorem and a constructive bound-state trial.
        c=next((j for j in range(len(rs)-1) if signs[j]*signs[j+1]<0),None)
        assert c is not None,(lo,hi,signs)
        first=brentq(lambda q:self.radial_zero(np.exp(q))[0],rs[c],rs[c+1],xtol=2e-10)
        B,S,Z=map(float,np.exp([lo,hi,first]))
        assert self.radial_zero(Z*.999)[1]==0 and self.radial_zero(Z*1.001)[1]==1
        return {'r_below_which_no_s_state_Bargmann_m':B,
                'r_above_which_s_state_certified_sine_Ritz_m':S,
                'r_first_zero_slope_m':Z,'mass_first_zero_slope_kg':self.mass(Z),
                'r_critical_shooting_to_Bargmann_ratio':Z/B,
                'r_Ritz_to_shooting_ratio':S/Z}
    def grid_state(self,R,ngrid,box_factor):
        xmax=max(box_factor,1+25*max(self.range)/R)
        x=np.linspace(0.,xmax,ngrid+2)[1:-1]
        dx=xmax/(ngrid+1)
        EU=HBARC**2/(2*self.mu(R)*R**2)
        D=2/dx**2+self.potential(x*R,R)/EU
        O=np.full(ngrid-1,-1/dx**2)
        e,u=eigh_tridiagonal(D,O,select='i',select_range=(0,0),check_finite=False)
        # A continuous compact-support sine Ritz upper is kept separate;
        # a finite-difference eigenvalue spends its own numerical error budget.
        sol=u[:,0]**2
        return {'grid_points':ngrid,'outer_R_over_host_R':xmax,
                'energy_eV':float(e[0]*EU),'rms_radius_m':float(R*np.sqrt(sol@(x*x))),
                'inside_probability':float(sol[x<1].sum())}
    def sample(self,R,grid=False):
        depth=self.depth(R)
        b=self.bargmann(R)
        hi=self.sufficient_sine_upper(R)
        row={'radius_m':R,'host_mass_kg':self.mass(R),'center_depth_eV':depth,
             'surface_depth_eV':-float(self.potential(R,R)),'Bargmann_s_upper':b,
             'sine_variational_upper_eV':hi,'no_state_certified_in_this_fixed_host':b<1,
             'bound_certified_in_this_fixed_host':hi<0,
             'deepest_temperature_K':depth/K_B,
             'max_log_equilibrium_enrichment_at_fixed_chemical_potential':{
                  str(T):depth/(K_B*T) for T in (2.7255,77.,273.15,300.,1000.)}}
        assert not (hi<0 and b<1)
        if grid and b>=.8:
            runs=[self.grid_state(R,1200,3.),self.grid_state(R,2400,5.)]
            row['independent_box_eigenvalue_controls']=runs
            row['FD_binding_eV_noncertain_if_near_zero']=max(0.,-runs[-1]['energy_eV'])
        return row
    def info(self):
        dinf=sum(self.pref)
        return {'mABC_eV':self.mABC,'source_density_kg_m3':self.rho,
                'source_density_H_numbers_m3':self.n,
                'scalar_ranges_m':self.range.tolist(),'Q_ordinary':self.qH.tolist(),
                'Q_mana_ABC':self.qABC.tolist(),
                'infinite_medium_depth_eV':float(dinf),
                'infinite_medium_depth_temperature_K':float(dinf/K_B),
                'minimum_model_density_to_reach_depth_kT_300_kg_m3':float(self.rho*K_B*300/dinf),
                'ordinary_self_shift_inf_eV_per_H_linear_proxy':float(self.qH@self.local_field_sat),
                'maximum_local_mana_Wilson_argument_saturated':float(np.max(abs(self.local_field_sat))*self.row['W_mana_scale']*1e-12)}


def read_witnesses(root):
    original=json.loads((root/PAR/'constraint_intersections.json').read_text())
    rows=json.loads((root/PAR/'feasibility_scan.json').read_text())['rows']
    strict=original['counts'][DETECTOR]['flags']; wide=original['counts'][WIDE]['flags']
    def filt(flags):
        return [r for r in rows if all(r['classification_flags'][k] for k in flags)
                and r['kinetic_cross_c']==.01]
    # c=.01 is retained to audit the common matched dimer point; the scalar
    # calculation has exactly the same leading-order result for duplicate c=0.
    return original['common_anchor'],filt(strict),filt(wide)


def conditional_storage(sphere,R,row):
    """Analytic bound orbital count and dilute-equilibrium consistency, both conditional."""
    depth=sphere.depth(R)
    super_mu=sphere.mABC  # Infinite host maximizes count vs reduced one-probe mass.
    I=float(2*super_mu/HBARC**2*((sphere.pref*sphere.range**2)@moment_shape(R/sphere.range)))
    # To certify the largest permissible l, bound sup r^2 |V| by center depth
    # inside the source and analytic mode-wise maxima outside it. Beyond R,
    # r^2 |V_i| is a constant times r exp(-r/range_i).
    xp=np.maximum(R,sphere.range)
    exterior=sum(float(a*yukawa_shape(xx,R,L))*xx*xx for a,xx,L in zip(sphere.pref,xp,sphere.range))
    C=2*super_mu/HBARC**2*max(R*R*depth,exterior)
    lmax=int(np.floor(np.sqrt(.25+C)-.5))
    # Replace each strict mathematical '<' by the inclusive floor, a conservative upper.
    # A tiny upward margin avoids an integer underestimate due to roundoff.
    I*=1+1e-12
    lmax+=1
    norb=sum((2*l+1)*int(np.floor(I/(2*l+1))) for l in range(lmax+1))
    f_target=row['min_mass_fraction_if_mana_added_to_independent_calibrated_background']
    mhost=sphere.mass(R)
    target_mass=f_target*mhost
    vol=4*np.pi*R**3/3
    n_req=target_mass/(sphere.mABC*EV_KG*vol)
    lamtherm=np.sqrt(2*np.pi)*HBARC/np.sqrt(sphere.mABC*K_B*300)
    ambient_supplied_requirement=n_req*np.exp(-depth/(K_B*300))
    return {'witness':tag(row),'radius_m':R,'ordinary_host_mass_kg':mhost,
            'capacity_if_noninteracting_single_spin_fermions_in_this_fixed_field_only':{
                'orbital_upper':norb,'max_l_upper_for_count':lmax,'Bargmann_moment':I,
                'max_r2_2mu_V_over_hbarc2_upper':C,'ABC_mass_kg_upper_one_per_orbital':norb*sphere.mABC*EV_KG},
            'one_site_assumption_used':False,'target_mana_mass_kg_if_same_volume_linear_readout':target_mass,
            'minimum_mean_ABC_number_density_for_target_m3':n_req,
            'notional_room_temp_MB_reservoir_density_lower_m3':ambient_supplied_requirement,
            'room_temp_thermal_wavelength_m':lamtherm,
            'notional_required_phase_space_density_at_room_temp':ambient_supplied_requirement*lamtherm**3,
            'MB_valid_at_target':bool(ambient_supplied_requirement*lamtherm**3<.1),
            'ratio_conditional_fermion_orbital_mass_upper_to_target':norb*sphere.mABC*EV_KG/target_mass,
            'boson_note':'No Pauli occupancy cap in an ideal external well; this is not a physical bosonic capacity. Chemical potential, self-interaction, condensation, and back-reaction remain uncomputed.'}


def tag(r):
    fields=('m0_eV','alpha0','mphi_eV','W_mana_scale','W_ordinary_scale','kinetic_cross_c',
            'min_mass_fraction_if_mana_added_to_independent_calibrated_background')
    return {k:r[k] for k in fields}


CHARGES=((1,0,0),(-1,0,0),(0,2,0),(0,-1,2),(0,-1,-2))
NAMES='peABC'


def charge(species):
    return list(map(sum,zip(*(CHARGES[NAMES.index(a)] for a in species))))


def dimer_energy(pair,m,g):
    i,j=map(NAMES.index,pair)
    mu=m[i]*m[j]/(m[i]+m[j])
    if g[i][j]>=0:return 0.
    return -mu*(float(g[i][j])*ALPHA)**2/2


def charged_route(r):
    ratio=F(str(r['alpha0']/ALPHA))
    c=F(str(r['kinetic_cross_c']))
    g,meta=calibrated_portal(1.,c,ratio)
    m=(MP,ME,r['m0_eV'],r['m0_eV'],r['m0_eV'])
    defs=('pA','eB','eC')
    d={}
    for lab in defs:
        i,j=map(NAMES.index,lab)
        mu=m[i]*m[j]/(m[i]+m[j])
        alpha_pair=abs(float(g[i][j])*ALPHA)
        d[lab]={'net_bare_gauge_charge':charge(lab),'binding_energy_eV':-dimer_energy(lab,m,g),
                'bohr_radius_m':HBARC/(mu*alpha_pair),'E_b_over_kT_300':-dimer_energy(lab,m,g)/(K_B*300)}
    eh=dimer_energy('pe',m,g)
    gap_ABC=min(dimer_energy(lab,m,g) for lab in ('AB','AC','BC'))
    # A valid asymptotically separated trial upper for pe+ABC; the heavy
    # gauge-neutral trimer can only lower the threshold relative to this.
    # This does not require knowing the exact three-body energy, or extrapolating an equal-mass Ritz error.
    final_upper=eh+gap_ABC
    combos=[]
    for b,c1 in (('eB','C'),('eC','B')):
        initial_energy=dimer_energy('pA',m,g)+dimer_energy(b,m,g)
        lab='pA'+b+c1
        q=charge(lab)
        assert q==[0,0,0] and initial_energy>final_upper
        combos.append({'projected_initial_parts':['pA',b,c1],'total_bare_gauge_charge':q,
                       'exact_asymptotic_two_dimer_plus_single_energy_eV':initial_energy,
                       'competing_H_plus_ABC_threshold_upper_eV':final_upper,
                       'lower_bound_on_exothermicity_to_separated_ordinary_mana_eV':initial_energy-final_upper,
                       'competing_channel_directly_certifiable':'At minimum H + strongest mana dimer + remaining mono is lower; a bound ABC, where certified separately, only lowers it.',
                       'warning':'Energetically open only, not a transition matrix element or capture probability.'})
    return {'witness':tag(r),'ordinary_and_mana_masses_eV':m,'K':meta['K'],
            'visible_alpha_calibrated_exact_pair':meta['alpha_ordinary_matched_exact'],
            'exact_coulomb_charged_mixed_dimers':d,'energetic_growth_channels':combos,
            'adding_electron_to_pA_only':{'remaining_bare_gauge_charge':charge('peA'),
                      'claim':'Ordinary neutralization alone leaves mana charge.'},
            'charge_constraints_for_rank2':'Using these five constituents, zero total charge under all three massless fields requires N_p=N_e, N_A=N_B=N_C. The criterion is unchanged by invertible kinetic mixing.'}


def write(root,p,x):
    file=root/p
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda y:y.item())+'\n')
    tmp.replace(file)


def plot(root,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for idx,r in enumerate(rows):
        p=r['fixed_sphere_samples']
        xx=[z['host_mass_kg'] for z in p]
        ax[0].loglog(xx,[z['deepest_temperature_K'] for z in p],'o-',label=f'Witness {idx+1}')
        ax[1].loglog(xx,[z['Bargmann_s_upper'] for z in p],'o-')
    ax[0].axhline(2.7255,ls='--',color='k',label='2.73 K reference')
    ax[1].axhline(1.,ls='--',color='k',label='No-state boundary')
    ax[0].set(title='Well depth is far below thermal scales',xlabel='Host mass (kg)',ylabel='Depth / kB (K)')
    ax[1].set(title='Large bodies can support a shallow state',xlabel='Host mass (kg)',ylabel='Bargmann upper moment')
    ax[0].legend();ax[1].legend()
    fn=root/FIG
    fn.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(fn,dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    a=p.parse_args()
    root=a.root
    anchor,strict,wide=read_witnesses(root)
    out=[]; storage=[]
    for r in strict:
        s=Sphere(r,anchor)
        cr=s.crit_radii()
        src=s.info()
        sam=[s.sample(s.radius(kg),grid=True) for kg in (1e-6,1.,1e3,1e6,1e9,1e12)]
        around=[s.sample(cr['r_first_zero_slope_m']*k,grid=True) for k in (.98,1.2,2.)]
        out.append({'witness':tag(r),'field':src,'critical_size':cr,'fixed_sphere_samples':sam,
                    'critical_size_controls':around})
        storage.append(conditional_storage(s,s.radius(1.),r))
        print(tag(r),src['infinite_medium_depth_eV'],cr,flush=True)
    ranked=sorted(wide,key=lambda r:sum(Sphere(r,anchor).pref),reverse=True)
    wide_top=Sphere(ranked[0],anchor).info()
    write(root,MAT/'collective_trapping.json',{'method':'Exact linear Yukawa convolution over finite ordinary homogeneous sphere. Source density 1000 kg/m^3 uses same hydrogen-mass proxy as Stage VI, not an assumed material equation of state. Finite sphere recoil reduced mass included for a single ABC. Gravity, surfaces, polarization, and scalar nonlinearities are not included.',
        'definition':'r-range Green function solved with regular center and decaying far field. Ground-state sufficiency uses an explicit compact radial sine trial; no-state Bargmann and independent zero-energy slope, with FD box checks when resolved.',
        'classification':'Conditional zero-temperature single-particle trapping in a fixed host at sufficiently large size. No ambient-temperature storage or formation claim.',
        'witness_c_dedup':'One c=.01 tag per physical row; Stage VI leading scalar source is explicitly c^0.',
        'strict_witness_count':len(strict),'wide_proxy_count':len(wide),
        'widest_prior_screen_max_saturated_depth_witness':tag(ranked[0]),
        'widest_prior_screen_max_saturated_depth':wide_top,
        'scope_capacity':'For a dilute thermal test at fixed external chemical potential, local equilibrium enrichment is at most exp(depth/kT). No flux or many-ABC chemical potential/occupancy relation is supplied by this one-probe model.',
        'cases':out})
    write(root,MAT/'storage_capacity.json',{'meaning':'No assumed sites per host atom. Conditional bound orbital count for noninteracting single-spin fermionic ABC in the same fixed spherical scalar field. For each l, n_l < I/(2l+1) and l(l+1) exceeding sup r^2 U rules out binding; spin degeneracy, host back-reaction and ABC self-interactions are not inferred.',
        'room_temperature_reservoir_note':'Exp(depth/kT) is only an ideal dilute equilibrium bound at fixed external chemical potential. The notional density needed to hit the Stage VI same-volume readout target is tested against n lambda_T^3, so an invalid classical approximation is not promoted to capacity.',
        'target_note':'Assumes independent calibrated background, same-volume density regime and the prior fixed-density linear readout only; neither a natural abundance nor an available occupancy.',
        'cases':storage})
    dd=[charged_route(r) for r in strict]
    write(root,MAT/'neutral_growth_channels.json',{'model':'Exact charged Coulomb dimers and bare charge neutrality at the same rank-II stage-VI witness points. No external confinement or new stabilizing potential.',
        'result':'Neutral stoichiometric assembly is allowed but energetically open rearrangement toward ordinary H and separated mana exists. No implication of a stable neutral bound complex, selectivity, reaction rate, or storage site.',
        'cases':dd})
    write(root,MAT/'ion_binding.json',{'scope':'Point ordinary p/e + one charged mana constituent only (exact Coulomb). Polarized neutral clusters, real multielectron ions, interfaces, and defects are not modeled here.',
        'cases':[{'witness':r['witness'],'dimers':r['exact_coulomb_charged_mixed_dimers']} for r in dd]})
    plot(root,out)

if __name__=='__main__':
    main()
