"""Aggregate computed stage II data; distinguish upper-bound evidence from proof."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from stage2_interactions import LABELS, ROOT, charge_data, dispersion


def read(name):
    return json.loads((ROOT/name).read_text())


def save(name, data):
    (ROOT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def render(s, pin, fro, structure):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    groups={g["candidate"]:g for g in s["cases"]}
    for short,label in zip(("I","II .25","II .5","II 1","II 2"), LABELS):
        row=groups[label]
        a=fro[label]["frozen_product"]
        p=pin[label]["fine"]
        ax[0,0].plot(a["radius"],a["potential"],label=short)
        ax[0,1].plot(p["radii"],p["relative_energy"],label=short)
        tail=np.linspace(5,15,50)
        ax[1,0].plot(tail,row["c6_nonretarded"]/tail**6,label=short)
        for j,x in enumerate(row["response_eigenvalues"]):
            ax[1,1].scatter(short,x,c=("#c54e60" if j else "#376b99"))
    ax[0,0].set(xlim=(0,5),xlabel="Fixed center distance",ylabel="Direct energy",title="Frozen neutral trimers")
    ax[0,1].set(xlim=(0,6),xlabel="Fixed center distance",ylabel="Energy relative to same-basis asymptote",
                title="Pinned relaxation (not converged)")
    ax[1,0].set_yscale("log")
    ax[1,0].set(xlabel="Center distance",ylabel="Attractive magnitude C6 / R^6",title="Nonretarded asymptotic dispersion")
    ax[1,1].set(ylabel="Susceptibility eigenvalues",title="Independent weak-field response modes")
    for j,a in enumerate(ax.flat):
        if j<2: a.axhline(0,color=".55",lw=.8)
        if j<3: a.legend(fontsize=8)
        a.grid(alpha=.2)
    fig.savefig(ROOT/"figures/stage2_interactions.png",dpi=160)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for index,(short,z) in enumerate(zip(("I","II .25","II .5","II 1","II 2"),s["cases"])):
        ax[0].scatter(index,z["numerical_gap"],label=short)
        ax[0].vlines(index,z["numerical_gap"]-z["six_resolution_indicator"],
                     z["numerical_gap"]+z["six_resolution_indicator"],color=".5")
        ax[1].scatter(index,z["six_energy_upper"],c="#386b86")
        ax[1].vlines(index,z["threshold_rigorous_lower"],z["threshold_variational_upper"],color="#b28047")
    for a in ax:
        a.set_xticks(range(5),("I","II .25","II .5","II 1","II 2"))
        a.grid(alpha=.25)
    ax[0].axhline(0,color=".55",lw=.8)
    ax[0].set(ylabel="Numerical breakup gap",title="Refinement scale (not confidence interval)")
    ax[1].set(ylabel="Energy",title="Six-body estimate vs threshold bounds")
    fig.savefig(ROOT/"figures/stage2_binding.png",dpi=160)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for a,key in zip(ax,("I_rank1_matched","II_rank2_eta_1")):
        d=fro[key]["frozen_product"]
        for name,values in zip(("AB","AC","BC"),d["pair_distance_probability"]):
            a.plot(d["radial_grid"],values,label=name)
        h=structure[key]["hexamer_radial_profiles"]
        if h:
            a.plot(h["radius"],h["species_pair_radial_probability_density"]["AA"]["values"],
                   "--",label="AA in six-body")
            a.plot(h["radius"],h["species_pair_radial_probability_density"]["BC"]["values"],
                   "--",label="BC in six-body")
        a.set(xlim=(0,4), xlabel="Pair distance",ylabel="Radial probability density",title=key)
        a.legend()
        a.grid(alpha=.2)
    fig.savefig(ROOT/"figures/stage2_structure.png",dpi=160)
    plt.close("all")


def main():
    base=read("few_body/neutral_trimer.json")
    six_data=read("few_body/neutral_hexamer.json")
    six=six_data["cases"]
    refine=ROOT/"few_body/neutral_hexamer_refinement.json"
    if refine.exists():
        d=json.loads(refine.read_text()); six += d["cases"] if isinstance(d,dict) else d
    frag={d["candidate"]:d for d in read("few_body/fragmentation_thresholds.json")["cases"]}
    resp={d["candidate"]:d for d in read("emergent_properties/trimer_response.json")["cases"]}
    pin={d["candidate"]:d for d in read("chemistry/pinned_relaxation.json")["rows"]}
    fro={d["candidate"]:d for d in read("chemistry/trimer_interactions.json")["rows"]}
    structure={}
    rows=[]
    model=[]
    for label in LABELS:
        s3=min(b["basis_ladder"][-1]["energy_upper"] for b in base["cases"]
               if b["candidate"]==label and b["masses"]==[1.,1.,1.])
        same=[z for z in six if z["candidate"]==label and z["masses_by_species"]==[1.,1.,1.]]
        s6=min(same,key=lambda z:z["best_dilated_upper"])
        r6=s6["basis_ladder"][-1]
        e6=s6["best_dilated_upper"]
        seed_final=[min(z["best_dilated_upper"] for z in same if z["seed"]==seed)
                    for seed in {z["seed"] for z in same}
                    if max(z["basis_ladder"][-1]["basis_size"] for z in same if z["seed"]==seed)==r6["basis_size"]]
        last=abs(r6["energy_upper"]-s6["basis_ladder"][-2]["energy_upper"])
        common=[r["energy_upper"] for z in same for r in z["basis_ladder"] if r["basis_size"]==96]
        window=max(last,(max(seed_final)-min(seed_final)) if seed_final else 0.,
                   (max(common)-min(common)) if common else 0.)
        lo,hi=frag[label]["threshold_lower"],frag[label]["threshold_upper"]
        assert lo<=hi
        for z in frag[label]["partitions"]:
            assert z["lower"]<=z["upper"]+1e-10
        q,gamma,g=charge_data(label)
        r=resp[label]["basis_ladder"][-1]
        c6=dispersion(r["deltas"], r["transition_dipoles"], np.ones(q.shape[1]))
        assert np.isclose(c6["c6_nonretarded"],r["C6_same_species"],rtol=1e-6)
        pinned=pin[label]["fine"]
        j=int(np.argmin(pinned["relative_energy"]))
        scale_attraction=6/(-np.minimum(g[np.triu_indices(3,1)],0).sum())
        scale_e3=np.sqrt(abs(-3.3063328450941256/s3))
        scales={}
        for name, scale in [("max_unlike_pair",1.),("total_attraction",scale_attraction),
                            ("match_rank1_trimer_energy",scale_e3)]:
            scales[name]=dict(coupling_factor=scale,e6=e6*scale**2,
                              numerical_gap=(hi-e6)*scale**2,c6=c6["c6_nonretarded"]/scale**4,
                              susceptibilities=[d/scale**3 for d in r["alpha_eigenvalues"]])
        assert len(frag[label]["partitions"])==65
        structure[label]={"trimer_rms_distances":[x["basis_ladder"][-1]["rms_pair_distance"]
                           for x in base["cases"] if x["candidate"]==label and x["masses"]==[1.,1.,1.]],
                          "hexamer_rms_distances":r6["rms_species_pair_distance"],
                          "hexamer_radial_profiles":s6.get("radial_profiles"),
                          "note":"RMS distances are rotation-invariant observables; they do not identify a unique geometry."}
        rows.append(dict(candidate=label,trimer_e3=s3,six_energy_upper=e6,
                         six_basis_size=r6["basis_size"],six_resolution_indicator=window,
                         threshold_rigorous_lower=lo,threshold_variational_upper=hi,
                         threshold_lower_partition=frag[label]["threshold_lower_partition"],
                         threshold_upper_partition=frag[label]["threshold_upper_partition"],
                         numerical_gap=hi-e6,strict_stability_proven=e6<lo-1e-8,
                         numerical_gap_to_two_stage1_trimers=2*s3-e6,
                         frozen_contact=fro[label]["frozen_contact_repulsion"],
                         frozen_grid_minimum=fro[label]["sampled_frozen_minimum"],
                         pinned_minimum=dict(radius=pinned["radii"][j],same_basis=pinned["relative_energy"][j],
                                             relative_to_stage1_trimers=pinned["pinned_energy"][j]-2*s3),
                         pinned_basis_change=pin[label]["maximum_curve_difference"],
                         response_eigenvalues=r["alpha_eigenvalues"],
                         first_active_transition_ritz=r["lowest_dipole_active_gap_Ritz"],
                         normalizations=scales, **c6))
    p=ROOT/"chemistry/exchange_statistics.json"
    if "exchange_and_radial_diagnostics" in six_data:
        save("chemistry/exchange_statistics.json",{
            "ground_sector": "Spin-independent scalar Hamiltonian; spatially symmetric nodeless ground infimum via positivity and permutation averaging. This equals distinguishable and boson absolute lowest energy.",
            "spin_half": "Two fermions of each distinct species can each occupy a spin singlet; the spatially symmetric sector is allowed. This does not imply equality for polarized (space-antisymmetric) sectors.",
            "B_and_C": "Separate particle species in both models; identical charge magnitudes in I do not impose exchange between B and C.",
            "polarized_sectors": "Not determined from the ground-sector calculation.",
            "variational_control": six_data["exchange_and_radial_diagnostics"]})
    p=ROOT/"few_body/hexamer_dmc.json"
    result=dict(stage=2, cases=rows, status="numerical_ground_sector_binding_candidates_no_rigorous_breakup_proof",
                dmc_crosscheck=(p.relative_to(ROOT).as_posix() if p.exists() else None),
                caveats=["The true lowest fragmentation threshold is bracketed, not known exactly.",
                         "The resolution indicator is a finite-basis diagnostic, not a bound on the numerical error.",
                         "Pinned two-cluster geometry deletes the relative kinetic term and biases channels.",
                         "C6 is nonretarded, not a fit to the short-range pinned curve.",
                         "No dissociation under finite fields, shape isomers, nor bulk phases established."])
    save("summary_stage2.json",result)
    save("chemistry/structural_analysis.json",structure)
    render(result,pin,fro,structure)
    for r in rows:
        print(r["candidate"], r["six_energy_upper"],r["numerical_gap"],r["six_resolution_indicator"],
              r["strict_stability_proven"],r["c6_nonretarded"])


if __name__=="__main__":
    main()
