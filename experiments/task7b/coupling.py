"""Portal clocks only: never infer a coupled outcome from a clock ratio."""
from __future__ import annotations

import csv
import json
from math import isclose

HBAR_EV_S = 6.582119569e-16


def sets_from_sources(root):
    with (root / "results/task1/representative_sets.csv").open() as f:
        task1 = {r["name"].split("_")[1]: r for r in csv.DictReader(f)}
    baseline = json.loads((root / "results/task7a/summary.json").read_text())
    rates = baseline["item3"]["per_set"]
    preliminary = baseline["sets"]["E"]
    assert preliminary["status"] == baseline["set_E_status"] == "preliminary_unadopted"
    output = {}
    for key, source in rates.items():
        src = task1.get(key, {**preliminary, "M_eV": preliminary["M"], "Lambda_eV": preliminary["Lambda"]})
        for a, b in {"M_eV": "M_eV", "Lambda_eV": "Lambda_eV", "kappa": "kappa",
                     "lam6": "lam6", "xi": "xi",
                     "lam4": "lam4" if key == "E" else "lam4_phys"}.items():
            assert isclose(float(src[b]), source[a], rel_tol=1e-11), (key, a)
        scale = 4 * source["M_eV"] / (source["kappa"] * source["rho_sat_eV2"])
        clocks = source["rates"]
        assert isclose(1 / scale, clocks["Gamma_ann_coherent_resonance_scale_eV"])
        output[key] = {
            "name": source["name"], "status": source["status"],
            "xi": source["xi"], "M_eV": source["M_eV"],
            "rho_reference_eV2": source["rho_sat_eV2"],
            "tau_ann_s": 1 / clocks["Gamma_ann_incoherent_s"],
            "tau_mathieu_s": scale * HBAR_EV_S,
            "tau_4to2_incoherent_s": 1 / clocks["Gamma_4to2_s"],
            "gamma_spin_over_gamma_mathieu_task7a":
                clocks["Gamma_spin_eV"] * scale if key != "D" else None,
        }
    assert output["E"]["status"] == "preliminary_unadopted"
    return output


def comparison(sets, kg_periodic, kg_droplets):
    rows = {}
    for key, p in sets.items():
        rows[key] = []
        for geometry, cases in (("periodic", kg_periodic), ("finite", kg_droplets)):
            for case in cases:
                if not isclose(float(case["xi"]), p["xi"]):
                    continue
                tau_mt = case.get("common_tau_sep") if geometry == "periodic" else None
                finite_candidate = case.get("tau_sep") if geometry == "finite" else None
                if not case.get("conservation_ok", True):
                    tau_mt = None
                t_end = case.get("t_end")
                tau = tau_mt * HBAR_EV_S / p["M_eV"] if tau_mt is not None else None
                window = t_end * HBAR_EV_S / p["M_eV"] if t_end is not None else None
                t_m = p["tau_mathieu_s"]
                t_a = p["tau_ann_s"]
                if tau is not None:
                    verdict = ("separation_faster_than_one_reference_efold"
                               if tau < t_m else "separation_slower_than_one_reference_efold")
                elif finite_candidate is not None:
                    verdict = "finite_charged_candidate_not_confirmed_as_early_separation"
                elif window is not None and window >= t_m:
                    verdict = "no_completion_by_one_reference_efold"
                else:
                    verdict = "not_resolved_within_run"
                rows[key].append({
                    "geometry": geometry,
                    "dimension": case.get("dimension", case.get("dim")),
                    "density_ratio": case.get("density_ratio"),
                    "mixture_ratio": case.get("ratio"),
                    "radius_ratio": case.get("radius_ratio"),
                    "tau_sep_s": tau, "observation_window_s": window,
                    "finite_candidate_time_s": (finite_candidate * HBAR_EV_S / p["M_eV"]
                                                if finite_candidate is not None else None),
                    "tau_sep_over_tau_mathieu": tau / t_m if tau is not None else None,
                    "tau_sep_over_tau_ann": tau / t_a if tau is not None else None,
                    "censoring": "not_observed" if tau is None else "observed",
                    "verdict": verdict,
                })
    return rows
