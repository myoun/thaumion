"""Run the three Model A experiments and write auditable Task 5 artifacts."""

import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import warnings

# The prescribed command runs this file directly, outside the package import path.
ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import matplotlib
import numpy as np
import scipy

matplotlib.use("Agg")
matplotlib.rcParams["axes.unicode_minus"] = False
from matplotlib import pyplot as plt
from matplotlib.text import Text

from experiments.task1.model_a_physics import ModelAParams, saturation_properties
from experiments.task5.collisions_and_vortices import run_dynamics
from experiments.task5.finite_temperature import run_thermal
from experiments.task5.relativistic_tov import run_tov

RESULTS = ROOT / "results" / "task5"
FIGURES = ROOT / "results" / "figures" / "task5"


def representative_sets():
    return {"A": ModelAParams(1.0, 0.01, 10.0, kappa=1e-8, name="A"),
            "B": ModelAParams(1e-4, 0.01, 1e-3, kappa=1e-3, name="B"),
            "C": ModelAParams(1e3, 0.01, 1e4, kappa=1e-6, name="C"),
            "D": ModelAParams(1.0, 0.1, 10 * math.sqrt(2), kappa=1e-8, name="D")}


def save_csv(name, rows):
    columns = dict.fromkeys(key for row in rows for key in row)
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, filename):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"Glyph .* missing from font")
        fig.canvas.draw()
        labels = [text.get_text() for text in fig.findobj(Text) if text.get_text()]
        if any(not label.isascii() for label in labels):
            raise ValueError(f"Non-ASCII plot label in {filename}")
        fig.savefig(FIGURES / filename, dpi=145, metadata={"Description": " | ".join(dict.fromkeys(labels))})
    plt.close(fig)


def plot_collisions(rows):
    fig, panels = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharex=True, sharey=True)
    markers = {"single_remnant": "o", "two_remnants_head_on": "s", "two_remnants_crossed": ">",
               "two_remnants_deflected": "<", "fragmented": "*", "dispersed": "+", "transient": "x"}
    for axis, dimension, impact in zip(panels.flat, (2, 2, 3, 3), (0, 3, 0, 2)):
        for fate, marker in markers.items():
            points = [row for row in rows if row["dimension"] == dimension
                      and row["impact_in_healing_units"] == impact and row["outcome"] == fate]
            if points:
                axis.scatter([row["phase_over_pi"] for row in points], [row["v_over_v_landau"] for row in points],
                             marker=marker, s=75, label=fate.replace("_", " "))
        axis.set(title=f"{dimension}D, impact parameter {impact}", xlabel="Relative phase / pi",
                 ylabel="Incoming speed / Landau speed", xticks=[0, 0.5, 1])
        axis.legend(loc="best", fontsize=7, frameon=False)
    save_figure(fig, "collision_outcomes.png")


def plot_vortices(rows):
    fig, (core, winding) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for q in (1, 2):
        profile = [row for row in rows if row["q"] == q and row["r"] != ""]
        history = [row for row in rows if row["q"] == q and row["r"] == ""]
        core.plot([row["r"] for row in profile], [row["n"] for row in profile], label=f"Winding {q}")
        winding.step([row["time"] for row in history], [row["q1_count"] for row in history],
                     where="post", label=f"Initial winding {q}")
    core.set(xlabel="Radius / healing length", ylabel="Density / saturation density")
    winding.set(xlabel="Scaled time", ylabel="Singly charged cores")
    core.legend(frameon=False)
    winding.legend(frameon=False)
    save_figure(fig, "vortex_profiles.png")


def plot_thermal(rows, summary):
    fig, (gas, liquid) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, values in summary.items():
        track = [row for row in rows if row["set"] == name and row["T_over_binding"] > 0]
        temperature = [row["T_over_binding"] for row in track]
        density = values["cold_liquid_density_ev3"]
        gas.semilogy(temperature, [row["n_vapor"] / density for row in track], label=f"Set {name}")
        liquid.plot(temperature, [row["n"] / density - 1 for row in track], label=f"Set {name}")
    gas.set(xlabel="Temperature / binding energy", ylabel="Vapor density / cold liquid density")
    liquid.set(xlabel="Temperature / binding energy", ylabel="Relative liquid density shift")
    gas.legend(frameon=False)
    liquid.legend(frameon=False)
    save_figure(fig, "thermal_coexistence.png")


def plot_tov(rows, summary):
    fig, (curves, cuts) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, values in summary.items():
        track = [row for row in rows if row["set"] == name]
        stable = [row for row in track if row["branch"] == "connected_stable"]
        unstable = [stable[-1], *[row for row in track if row["branch"] != "connected_stable"]]
        line, = curves.loglog([row["radius_m"] for row in stable], [row["mass_kg"] for row in stable], label=f"Set {name}")
        curves.loglog([row["radius_m"] for row in unstable], [row["mass_kg"] for row in unstable], color=line.get_color(), alpha=0.45)
        cuts.scatter(name, values["peak"]["rho_over_lambda2"], color=line.get_color())
    for cutoff in (0.1, 1.0):
        cuts.axhline(cutoff, color="black", linestyle="--", alpha=0.6, label=f"Density cut {cutoff:g}")
    curves.set(xlabel="Radius [m]", ylabel="Gravitational mass [kg]")
    cuts.set(xlabel="Representative set", ylabel="Central field density / cutoff squared", yscale="log")
    curves.legend(frameon=False)
    cuts.legend(frameon=False)
    save_figure(fig, "tov_and_eft_limits.png")


def main():
    start = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    sets = representative_sets()
    thermal, thermal_rows = run_thermal(sets)
    print("5-B: finite-temperature and evaporation tables calculated", flush=True)
    tov, tov_rows = run_tov(sets)
    print("5-C: exact EOS TOV sequences and EFT cuts calculated", flush=True)
    dynamics, collisions, evolution, vortices = run_dynamics()
    print("5-A: collision and vortex trajectories calculated", flush=True)
    for filename, rows in (("collision_outcomes.csv", collisions), ("collision_history.csv", evolution),
                           ("vortex_profiles_and_history.csv", vortices), ("thermal_coexistence.csv", thermal_rows),
                           ("tov_mass_radius.csv", tov_rows)):
        save_csv(filename, rows)
    plot_collisions(collisions)
    plot_vortices(vortices)
    plot_thermal(thermal_rows, thermal)
    plot_tov(tov_rows, tov)
    dynamics["collision_max_norm_drift"] = max(row["norm_max_rel_drift"] for row in collisions)
    dynamics["collision_max_energy_drift"] = max(row["energy_max_rel_drift"] for row in collisions)
    dynamics["physical_gp_scales"] = {}
    for name, params in sets.items():
        if params.xi >= 10:
            a, b = params.a_tree_ev_m2, params.b_eff_ev_m5
            n_sat = a / (2 * b)
            binding = a * n_sat / 2
            dynamics["physical_gp_scales"][name] = {"n_sat_ev3": n_sat, "energy_ev": binding,
                "healing_length_ev_inverse": 1 / math.sqrt(2 * params.mass_ev * binding),
                "sound_speed_over_c": math.sqrt(2 * binding / params.mass_ev),
                "exact_cold_sound_speed_over_c": math.sqrt(saturation_properties(params)["cs2_sat"])}
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "matplotlib": matplotlib.__version__, "platform": platform.platform()}
    report = {"versions": versions, "glyph_warning_count": 0, "parameters": {k: asdict(v) for k, v in sets.items()},
              "dynamics": dynamics, "thermal": thermal, "tov": tov, "elapsed_seconds": time.perf_counter() - start}
    (RESULTS / "environment.txt").write_text("\n".join(f"{key}={value}" for key, value in versions.items())
                                              + "\nmatplotlib_backend=Agg\nOPENBLAS_NUM_THREADS=1\n", encoding="utf-8")
    (RESULTS / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, star in tov.items():
        print(f"Set {name}: Mmax={star['peak']['mass_kg']:.8e} kg, R={star['peak']['radius_m']:.8e} m, "
              f"rho_c/Lambda^2={star['peak']['rho_over_lambda2']:.8g}, "
              f"EFT(0.1,1)={[cut['peak_in_cutoff'] for cut in star['eft']]}")
    print(f"Collision norm drift {dynamics['collision_max_norm_drift']:.3e}; "
          f"energy drift {dynamics['collision_max_energy_drift']:.3e}; "
          f"elapsed {report['elapsed_seconds']:.2f} s")


if __name__ == "__main__":
    main()
