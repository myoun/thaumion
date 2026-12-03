"""Reproduce Task 7B without writing any Task 1--7A inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import warnings

import numpy as np

from task7b.coupling import comparison, sets_from_sources
from task7b.report import write_report

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/task7b"
FIG = ROOT / "results/figures/task7b"
REPORT = ROOT / "reports/task7b-phase-separation.md"
INPUTS = ("results/task1", "results/task2", "results/task3", "results/task4",
          "results/task5", "results/task6", "results/task7a")


def fingerprint_inputs():
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for group in INPUTS for p in sorted((ROOT / group).rglob("*")) if p.is_file()}


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def normal_row(raw, engine):
    row = dict(raw)
    row.update(engine=engine,
               dimension=row.get("dimension", row.get("dim")),
               density_ratio=row.get("density_ratio"),
               radius_ratio=row.get("radius_ratio", row.get("radius")),
               ratio=row.get("ratio", row.get("mixture_ratio")),
               outcome=row.get("outcome", row.get("classification")),
               separation_final=row.get("separation_final", row.get("final_separation")))
    if engine == "GP":
        time = row.get("time_t0", [])
        s = row.get("separation", [])
        scale = 32 * row["xi"] / 3
        tau = row.get("separation_time_t0")
        row["trace"] = {"t": [t * scale for t in time], "separation": s}
        row["t_end"] = time[-1] * scale if len(time) else None
        row["tau_sep"] = tau * scale if tau is not None else None
    else:
        provisional = row.get("class_label")
        row["outcome"] = {"C_candidate": "C"}.get(provisional, "U") if row["radius_ratio"] is not None else None
    if row["radius_ratio"] is None:
        trace = row["trace"]
        ts = np.asarray(trace["t"])
        baseline = abs((row["ratio"] - 1) / (row["ratio"] + 1))
        excess = np.asarray(trace.get("separation_excess",
                                       (np.asarray(trace["separation"]) - baseline)/(1-baseline)))
        window = max(12., 2*row["xi"])
        row["common_tau_sep"] = next((float(t) for i, t in enumerate(ts)
                                      if (j := np.searchsorted(ts, t+window)) < len(ts)
                                      and np.all(excess[i:j+1] >= .8)), None)
    if engine == "KG" and row["radius_ratio"] is not None:
        row["domain_distance"] = row["trace"]["candidate_distance_over_ell"][-1]
        row["residual_proxy_fraction"] = 1 - row["trace"]["core_purity"][-1]
        tr = row["trace"]
        i = next((i for i, (a, b, e) in enumerate(zip(tr["positive_candidate_components"],
                  tr["negative_candidate_components"], tr["candidate_energy_fraction"]))
                  if a > 0 and b > 0 and e >= .2), None)
        names = ("t", "candidate_energy_fraction", "center_action_proxy",
                 "candidate_distance_over_ell", "rms_radius_over_ell", "absorbed_energy_fraction")
        row["first_opposite_candidates_20pct_energy"] = (
            {name: tr[name][i] for name in names if name in tr} if i is not None else None)
        row["initial_rms_radius_over_ell"] = tr["rms_radius_over_ell"][0]
        row["first_center_proxy_below_nr_cross_Mt"] = next(
            (t for t, n in zip(row["trace"]["t"], row["trace"].get("center_action_proxy", []))
             if n < 1/(1-9/(16*row["xi"]))), None) if row["xi"] >= 10 else None
    row["yield_fraction"] = None  # purity alone does not identify a bound Q-ball
    row["residual_mixture_fraction"] = row.get("residual_dense_mixed_fraction")
    row.setdefault("domain_distance", row.get("leading_opposite_centroid_distance_ell0"))
    row["survival_time"] = (row["pair_persistent_to_end_lower_bound_t0"] * scale
                            if engine == "GP" and row.get("pair_persistent_to_end_lower_bound_t0") is not None
                            else row.get("candidate_lifetime"))
    return row


def plot_results(summary):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/thaumion-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for i, dim in enumerate((1, 2)):
        for engine in ("GP", "KG"):
            pool = [r for r in summary["periodic"][engine] if r["dimension"] == dim
                    and np.isclose(r["xi"], 100) and r["ratio"] == 1 and r.get("quality_ok", True)]
            for dens in (0.6, 1.2):
                if not pool:
                    continue
                r = next((z for z in pool if np.isclose(z["density_ratio"], dens)), None)
                if r is None and engine == "GP" and dim == 2:
                    r = next((z for z in summary["gp_early_2d_refinement"]
                              if z["ratio"] == 1 and z["density_ratio"] == dens and z["refinement"] == "base"), None)
                if r is None:
                    continue
                ext = [e for e in summary["kg_extensions"]["periodic"] if engine == "KG"
                       and e["dimension"] == dim and np.isclose(e["xi"], 100) and e["ratio"] == 1
                       and e["density_ratio"] == r["density_ratio"]]
                trace = max(ext, key=lambda e: e["t_end"])["trace"] if ext else r["trace"]
                if len(trace["t"]) and len(trace["separation"]):
                    ts, ss = np.asarray(trace["t"]), np.asarray(trace["separation"])
                    check = ", early only" if r.get("refinement") == "base" else ""
                    ax[i, 0].plot(ts, ss, label=f"{engine}, {r['density_ratio']:g}{check}")
            vals = [(r["density_ratio"], r["separation_final"]) for r in pool
                    if r["separation_final"] is not None]
            if vals:
                x, y = np.asarray(sorted(vals)).T
                ax[i, 1].plot(x, y, "o-", label=engine)
        ax[i, 0].set(xlabel="Time (M t)", ylabel="Charge separation index",
                     title=f"Periodic evolution ({dim}D)")
        ax[i, 1].set(xlabel="Initial density / reference saturation", ylabel="Final index",
                     title=f"Final separation ({dim}D)")
        for a in ax[i]:
            if a.lines:
                a.legend(fontsize=8)
            a.grid(alpha=.2)
    fig.savefig(FIG / "periodic_gp_kg.png", dpi=150)
    plt.close(fig)

    outcomes = {"A": "#e6aa43", "B": "#3a906b", "C": "#7288aa", "U": "#b1b1b1"}
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for j, engine in enumerate(("GP", "KG")):
        for i, dim in enumerate((1, 2)):
            a = ax[i, j]
            rr = [r for r in summary["droplets"][engine] if r["dimension"] == dim
                  and np.isclose(r["xi"], 100)]
            for r in rr:
                x, y = r["radius_ratio"], r["density_ratio"]
                k = r["outcome"] or "U"
                k = k if k in outcomes else "U"
                a.scatter(x, y, marker="s", s=430, c=outcomes[k])
                a.annotate(k, (x, y), va="center", ha="center")
            if engine == "KG":
                for r in summary["kg_extensions"]["finite_sponge_refinements"]:
                    if (r.get("refinement") == "base" and r["dimension"] == dim
                        and r.get("first_opposite_candidates_20pct_energy")):
                        a.annotate("late pair", (r["radius_ratio"], r["density_ratio"]),
                                   xytext=(28, 5), textcoords="offset points", fontsize=8)
            a.set(xlabel="R0 / l0", ylabel="Center density / reference",
                  title=f"{engine} finite droplet ({dim}D)", xlim=(0, 45), ylim=(0.45, 1.75))
            a.set_xticks((5, 15, 40))
            a.grid(alpha=.18)
    fig.suptitle("A: mixed or neutral; B: separated; C: dispersed; U: unresolved")
    fig.savefig(FIG / "finite_phase_diagram.png", dpi=150)
    plt.close(fig)

    fig, a = plt.subplots(figsize=(10, 5), layout="constrained")
    for k, (label, p) in enumerate(summary["sets"].items()):
        a.scatter(k - .18, p["tau_mathieu_s"], marker="s", color="#ba4f4f",
                  label="Mathieu reference e-fold" if k == 0 else None)
        a.scatter(k + .18, p["tau_ann_s"], marker="o", color="#4b6587",
                  label="Incoherent annihilation" if k == 0 else None)
        rows = summary["portal_comparison"][label]
        found = [r["tau_sep_s"] for r in rows if r["tau_sep_s"] is not None]
        limits = [r["observation_window_s"] for r in rows if r["observation_window_s"] is not None]
        if found:
            a.scatter(k, min(found), marker="D", color="#318062",
                      label="Earliest observed nonlinear completion" if "Earliest observed nonlinear completion" not in a.get_legend_handles_labels()[1] else None)
        elif limits:
            a.scatter(k, max(limits), marker="^", facecolors="none", edgecolors="#318062",
                      label="Max observation window; no completion" if "Max observation window; no completion" not in a.get_legend_handles_labels()[1] else None)
    a.set_yscale("log")
    a.set_xticks(range(5), ("A", "B", "C", "D", "E (preliminary)"))
    a.set(ylabel="Time (s)", title="Uncoupled KG vs reference portal clocks")
    a.legend(fontsize=8)
    a.grid(alpha=.2)
    fig.savefig(FIG / "portal_clocks.png", dpi=150)
    plt.close(fig)


def write_csv(summary):
    cols = ("engine", "dimension", "xi", "density_ratio", "radius_ratio", "outcome",
            "t_end", "tau_sep", "separation_final", "yield_fraction",
            "residual_mixture_fraction", "domain_distance", "survival_time", "class_label", "censored_edge", "n0_in_tree_units",
            "pure_mask_energy_fraction", "final_candidate_energy_fraction",
            "scan", "boundary", "max_energy_error", "max_charge_error",
            "first_center_proxy_below_nr_cross_Mt", "residual_proxy_fraction")
    with (OUT / "phase_diagram.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for rows in summary["droplets"].values():
            w.writerows({"scan": "screen", **r} for r in rows)
        for key, rows in summary["kg_extensions"].items():
            if key.startswith("finite_"):
                w.writerows({"scan": key, **r} for r in rows)
        w.writerows({"scan": "finite_sponge", **r} for r in summary["gp_finite_sponge"])


def render(summary):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plot_results(summary)
    glyph = [str(w.message) for w in caught if "glyph" in str(w.message).lower()]
    assert not glyph, glyph
    summary["glyph_warning_count"] = len(glyph)
    summary["figures"] = sorted(p.relative_to(ROOT).as_posix() for p in FIG.glob("*.png"))
    write_csv(summary)


def compact_summary(summary):
    """Strip unused raw spatial slices and bulky per-step diagnostics from summary.json."""
    def _keep_plot_trace(row):
        if row.get("refinement") == "base" and row.get("ratio") == 1 and row.get("density_ratio") in (0.6, 1.2):
            return True
        if row.get("radius_ratio") is not None:
            return False
        xi = row.get("xi")
        dens = row.get("density_ratio")
        return (
            xi is not None and np.isclose(xi, 100)
            and row.get("ratio") == 1
            and dens is not None and any(np.isclose(dens, d) for d in (0.6, 1.2))
        )

    def _strip(obj):
        if isinstance(obj, list):
            for item in obj:
                _strip(item)
            return
        if not isinstance(obj, dict):
            return
        obj.pop("final_slice", None)
        for drop_list in ("time_t0", "separation", "edge_mass_fraction", "dense_mass_fraction", "peak_nref", "pure_pair"):
            if isinstance(obj.get(drop_list), list):
                obj.pop(drop_list, None)
        tr = obj.get("trace")
        if isinstance(tr, dict):
            far = tr.get("free_action_ratio")
            if isinstance(far, list) and len(far) and "free_action_ratio_final" not in obj:
                obj["free_action_ratio_final"] = far[-1]
            if _keep_plot_trace(obj):
                obj["trace"] = {"t": tr.get("t", []), "separation": tr.get("separation", [])}
            else:
                obj.pop("trace", None)
        for k, v in obj.items():
            if k != "trace":
                _strip(v)

    _strip(summary)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gp-cache", type=Path)
    p.add_argument("--gp-sponge-cache", type=Path)
    p.add_argument("--gp-early-refinement-cache", type=Path)
    p.add_argument("--kg-cache", type=Path)
    p.add_argument("--kg-extensions-cache", type=Path)
    p.add_argument("--render-only", action="store_true", help="Regenerate CSV and figures from saved summary")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        render(json.loads((OUT / "summary.json").read_text()))
        return
    from task7b import floquet, gp, interface, kg
    import scipy
    import matplotlib

    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/thaumion-xdg")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/thaumion-mpl")
    before = fingerprint_inputs()
    sets = sets_from_sources(ROOT)
    with warnings.catch_warnings(record=True) as interface_warnings:
        warnings.simplefilter("always")
        iface = interface.run(ROOT)
    assert not [w for w in interface_warnings if "glyph" in str(w.message).lower()]
    floquet_rows = floquet.run()
    print("interface complete", flush=True)
    gp_base = json.loads(args.gp_cache.read_text()) if args.gp_cache else {
        "periodic": gp.run_periodic(), "droplets": gp.run_droplets()}
    gp_p = sorted((normal_row(r, "GP") for r in gp_base["periodic"]),
                  key=lambda r: (r["dimension"], r["density_ratio"], r["ratio"]))
    gp_d = sorted((normal_row(r, "GP") for r in gp_base["droplets"]),
                  key=lambda r: (r["dimension"], r["density_ratio"], r["radius_ratio"]))
    if args.gp_sponge_cache:
        gp_open = [normal_row(r, "GP") for r in json.loads(args.gp_sponge_cache.read_text())]
    else:
        gp_open = [normal_row(r, "GP") for r in gp.run_open_checks()]
    gp_early = [normal_row(r, "GP") for r in (
        json.loads(args.gp_early_refinement_cache.read_text()) if args.gp_early_refinement_cache
        else gp.early_2d_convergence())]
    gp_c = gp.convergence()
    gp_linear = gp.check_linear()
    print("GP complete", flush=True)
    def read_group(path, pattern):
        return [json.loads(f.read_text()) for f in sorted(path.glob(pattern))]

    if args.kg_cache:
        raw_p = read_group(args.kg_cache, "periodic_*.json")
        raw_d = read_group(args.kg_cache, "drop_*.json")
        assert len(raw_p) == 72 and len(raw_d) == 30
    else:
        raw_p, raw_d = kg.run_periodic(), kg.run_droplets()
    kg_p = [normal_row(r, "KG") for r in raw_p]
    kg_d = [normal_row(r, "KG") for r in raw_d]
    if args.kg_extensions_cache:
        path = args.kg_extensions_cache
        long = read_group(path, "long_v2_*.json")
        opened = read_group(path, "open_*.json")
        band = read_group(path, "hardseed_*.json")
        periodic_refined = [{"refinement": f.stem.removeprefix("periodref_"), **json.loads(f.read_text())}
                            for f in sorted(path.glob("periodref_*.json"))]
        refined = [{"refinement": f.stem.removeprefix("openref_"), **json.loads(f.read_text())}
                   for f in sorted(path.glob("openref_*.json"))]
        kg_c = json.loads((path / "convergence.json").read_text())
    else:
        ext = kg.run_extensions()
        long = ext["long_periodic"] + ext["long_droplets"]
        opened = ext["open_droplets"]
        refined = [{"refinement": name, **row} for name, row in ext["open_refinement"].items()]
        band = ext["fixed_spinodal_seed_droplets"]
        periodic_refined = [{"refinement": name, **row} for name, row in ext["long_periodic_refinement"].items()]
        kg_c = kg.convergence()
    extension = {
        "periodic_refinements": [normal_row(r, "KG") for r in periodic_refined],
        "periodic": [normal_row(r, "KG") for r in long if r["radius_ratio"] is None],
        "finite_large_box": [normal_row(r, "KG") for r in long if r["radius_ratio"] is not None],
        "finite_sponge": [normal_row(r, "KG") for r in opened],
        "finite_sponge_refinements": [normal_row(r, "KG") for r in refined],
        "finite_sponge_seed_check": [normal_row(r, "KG") for r in band],
    }
    print("KG complete", flush=True)
    summary = {
        "task": "7B", "sets": sets, "set_E_status": sets["E"]["status"],
        "interface": iface, "linear_gp": gp_linear, "linear_kg_floquet": floquet_rows, "periodic": {"GP": gp_p, "KG": kg_p},
        "droplets": {"GP": gp_d, "KG": kg_d}, "convergence": {"GP": gp_c, "KG": kg_c},
        "kg_extensions": extension, "gp_finite_sponge": gp_open, "gp_early_2d_refinement": gp_early,
        "portal_comparison": comparison(sets, kg_p + extension["periodic"], kg_d +
                                        extension["finite_large_box"] + extension["finite_sponge"]),
        "portal_comparison_uses_common_periodic_completion": True,
        "assumptions": {
            "portal": "Fixed 7A reference density; one e-fold is not depletion time. No portal field evolved.",
            "kg_total_energy": "Closed-box energy is conserved. Outward redistribution is not a loss of total energy.",
            "particle_number": "Only signed charge is a KG Noether invariant. Mode populations are diagnostics.",
            "phases": "Unresolved or finite-observation classifications are not asymptotic phase boundaries.",
        },
        "prior_artifacts_sha256": before,
    }
    render(summary)
    assert fingerprint_inputs() == before
    write_report(REPORT, summary)
    compact_summary(summary)
    (OUT / "summary.json").write_text(json.dumps(summary, default=json_default, indent=2, allow_nan=False) + "\n")
    (OUT / "environment.txt").write_text(
        f"Python {platform.python_version()}\nPlatform {platform.system()} {platform.machine()}\n"
        f"NumPy {np.__version__}\nSciPy {scipy.__version__}\nMatplotlib {matplotlib.__version__}\n"
        "Run: MPLCONFIGDIR=/tmp/thaumion-mpl OPENBLAS_NUM_THREADS=1 python experiments/task7b_phase_separation.py\n"
        "Tests: python -m unittest discover -s tests -p test_task7b_acceptance.py -v\n"
    )
    print(f"task7b: verified {len(before)} read-only inputs; {len(gp_p)} GP and {len(kg_p)} KG periodic runs", flush=True)


if __name__ == "__main__":
    main()
