"""Common repository integrity, isolation, figure, and Korean report acceptance tests."""

import ast
import hashlib
import json
from pathlib import Path
import re
import struct
import unittest
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

from tests import REPO_ROOT

BASELINE_SHA256 = {
    "experiments/axion_em.py": "86fd94f01bc80accd5a17ebe99768a24b74cfc9d2d6ec85ab2d04d7f822b2789",
    "experiments/conversion_scales.py": "dbae782f5c0e39689d325356341612c30d4b1caf424d6aa6228e2e1292a2e1e5",
    "experiments/mana_dynamics.py": "5b03d79d3d05fa14de7b1e215dcd7c3352b2bd95b6dfb0b22026ef07c8d72691",
    "experiments/mana_equilibria.py": "9edb7bacd40b10a55aa948c5f1630614259f466b7862562fac6d6452f961abf2",
    "experiments/mana_model_selection.py": "81551952de07c9bd4747d4fdaeb8085322d507d883af623bf65dd28b78a18c38",
    "experiments/mana_potential.py": "64ed31ffe28b6d8bfc67487dca97273d042ecf0d00dc431cfeadbf9e27888614",
    "experiments/mana_quantum_d_check.py": "1890b6499cee95b747d31b52e0635928abdf03bd010599e14a691efde2182128",
    "experiments/matter_stability.py": "c80aef5a05b549dfcf13aa551a9cfd19efc55f7f52dffa01e4427e186c17d6b4",
    "experiments/model_a_eft_matching.py": "8ce28b44fd7a4ededdee4fb6717b9177f2b3686b1ace03221447e4701efa8bd8",
    "experiments/model_a_sextic_viability.py": "aeaf0f0b0facd6d401249dd9facea670a2ab98489ca8d8d9ea45731c71eadbbc",
    "results/axion-em-first-study.json": "bf4351d2efb0e1573c8e068dae7ad9b995e104e4e92d07ae8787ba9edee53a59",
    "results/conversion-scales.json": "97821fb24ac711cfff6d9a8396e8453360023ecdb9b4ed4c4c74d5563029e7f8",
    "results/mana-model-selection.json": "a18c33f92d146e1a1d38fa8477037d72e158d1b48ac60caaa3fe1e629110e5b2",
    "results/mana-quantum-d-check.json": "34cd7f066008eb7c1128ff10c42f8f44d84667a2957efce003e2da41fb710a08",
    "results/matter-stability-region.json": "02385dce495b57a9b7a4aba8cfbffdd62f2c3b4e202437a6f1eb4f4952b2d0a2",
    "results/model-a-eft-viability.json": "0a7796184dd70d761e1b33a8ee8b1a593066338e6d1626745b08ab8cfef39712",
    "research/notes/axion-em-first-study.md": "4977e789bdb90ed32ce57169a7fa153335d3f28458a05de2f18f0fa03d2e08d9",
    "research/notes/conversion-scales.md": "0e9f67d5fd859b4ef21e5c2cf5d8cc89efdca25ac81337120326c788049c62a8",
    "research/notes/mana-model-selection.md": "6b2c79295aaeb6c4c552a6a366536007c9975b6733ca5cb35c459a6e23eabfce",
    "research/notes/mana-quantum-d-check.md": "a238e817ee8e002d36fed7d4f776b66dfd6aa4892cca3e84b3fa0eec791cea3a",
    "research/notes/matter-stability-region.md": "d7cd278a18830b9fa259e623ca464344ff4093634a0818c71a06192180b0c6e8",
    "research/notes/model-a-eft-viability.md": "c0f0aaa1650be48cb433554a1af416aea585ac064696a6bf05308fee9c2cb8c2",
}

TASK1_EXPECTED_MODULES = [
    "experiments/task1/__init__.py",
    "experiments/task1/model_a_physics.py",
    "experiments/task1/parameter_scan.py",
    "experiments/task1/droplet_and_eos.py",
    "experiments/task1/energy_storage.py",
    "experiments/task1/run_task1.py",
]

TASK2_EXPECTED_MODULES = [
    "experiments/task2/__init__.py",
    "experiments/task2/media_properties.py",
    "experiments/task2/coupled_medium_solver.py",
    "experiments/task2/boundaries_and_mana.py",
    "experiments/task2/run_task2.py",
]

TASK1_REPORT = REPO_ROOT / "research/notes/task1-model-a-matter-and-storage.md"
TASK2_REPORT = REPO_ROOT / "research/notes/task2-medium-em-magic-interaction.md"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def _parse_imports(py_path: Path):
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((0, alias.name))
        elif isinstance(node, ast.ImportFrom):
            imports.append((node.level, node.module or ""))
    return imports


def _is_glyph_warning(w: warnings.WarningMessage) -> bool:
    msg = str(w.message).lower()
    return any(tok in msg for tok in ("glyph", "missing from font", "findfont", "cjk"))


def _check_png_valid(png_path: Path):
    data = png_path.read_bytes()
    if len(data) < 24:
        raise AssertionError(f"PNG too small: {png_path} ({len(data)} bytes)")
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"Invalid PNG signature: {png_path}")
    ihdr_len, ihdr_tag = struct.unpack(">I4s", data[8:16])
    if ihdr_tag != b"IHDR" or ihdr_len != 13:
        raise AssertionError(f"Missing or malformed IHDR in {png_path}")
    width, height = struct.unpack(">II", data[16:24])
    if width < 400 or height < 300:
        raise AssertionError(f"PNG dimensions too small ({width}x{height}): {png_path}")
    arr = mpimg.imread(str(png_path))
    if arr.size == 0 or float(np.std(arr)) < 1e-4:
        raise AssertionError(f"PNG image appears blank or zero-variance: {png_path}")


class TestCommonIntegrity(unittest.TestCase):
    def test_baseline_files_untouched(self):
        for rel_path, expected_hash in BASELINE_SHA256.items():
            full_path = REPO_ROOT / rel_path
            self.assertTrue(full_path.is_file(), f"Missing baseline file: {rel_path}")
            actual_hash = _sha256(full_path)
            self.assertEqual(
                actual_hash,
                expected_hash,
                f"Read-only baseline file was modified: {rel_path}",
            )

    def test_no_stray_workspace_clutter(self):
        self.assertFalse(
            (REPO_ROOT / "experiments" / "__init__.py").exists(),
            "experiments/__init__.py must NOT exist (PEP 420 namespace package rule).",
        )
        for forbidden in ("AGENTS.md", "GEMINI.md"):
            self.assertFalse(
                (REPO_ROOT / forbidden).exists(),
                f"Stray file {forbidden} must not exist in workspace root.",
            )

    def test_deliverable_files_present_and_inside_repo(self):
        for rel in TASK1_EXPECTED_MODULES + TASK2_EXPECTED_MODULES:
            p = (REPO_ROOT / rel).resolve()
            self.assertTrue(p.is_relative_to(REPO_ROOT.resolve()))
            self.assertTrue(p.is_file(), f"Missing module: {rel}")

        for task_name in ("task1", "task2"):
            res_dir = REPO_ROOT / "results" / task_name
            self.assertTrue((res_dir / "summary.json").is_file(), f"Missing {task_name}/summary.json")
            self.assertTrue((res_dir / "environment.txt").is_file(), f"Missing {task_name}/environment.txt")
            csv_files = list(res_dir.glob("*.csv"))
            self.assertGreaterEqual(len(csv_files), 1, f"Expected CSV outputs in {res_dir}")

        self.assertTrue(TASK1_REPORT.is_file(), f"Missing Task 1 report: {TASK1_REPORT}")
        self.assertTrue(TASK2_REPORT.is_file(), f"Missing Task 2 report: {TASK2_REPORT}")

    def test_task1_and_task2_parallel_isolation(self):
        task1_dir = REPO_ROOT / "experiments" / "task1"
        task2_dir = REPO_ROOT / "experiments" / "task2"
        self.assertTrue(task1_dir.is_dir(), "Missing experiments/task1/")
        self.assertTrue(task2_dir.is_dir(), "Missing experiments/task2/")

        for py_file in task1_dir.glob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            self.assertNotIn("results/task2", src, f"{py_file.name} references results/task2")
            for level, mod in _parse_imports(py_file):
                if level == 0:
                    self.assertNotIn("task2", mod, f"{py_file.name} imports task2 ({mod})")
                    self.assertNotIn("axion_em", mod, f"{py_file.name} imports axion_em")
                    self.assertNotIn("dedalus", mod, f"{py_file.name} imports dedalus")
                    self.assertNotIn("pytest", mod, f"{py_file.name} imports pytest")

        for py_file in task2_dir.glob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            self.assertNotIn("results/task1", src, f"{py_file.name} references results/task1")
            for level, mod in _parse_imports(py_file):
                if level == 0:
                    self.assertNotIn("task1", mod, f"{py_file.name} imports task1 ({mod})")
                    self.assertNotIn("axion_em", mod, f"{py_file.name} imports axion_em")
                    self.assertNotIn("dedalus", mod, f"{py_file.name} imports dedalus")
                    self.assertNotIn("pytest", mod, f"{py_file.name} imports pytest")

    def test_figures_valid_png_and_english_labels_no_glyph_warnings(self):
        for task_name in ("task1", "task2"):
            fig_dir = REPO_ROOT / "results" / "figures" / task_name
            self.assertTrue(fig_dir.is_dir(), f"Missing figure directory: {fig_dir}")
            pngs = sorted(fig_dir.glob("*.png"))
            self.assertGreaterEqual(len(pngs), 3, f"Expected >= 3 PNG figures in {fig_dir}, found {len(pngs)}")
            for png in pngs:
                _check_png_valid(png)

        # Verify matplotlib text calls in task1 & task2 Python files use ASCII-only plot labels
        plot_methods = {
            "set_xlabel", "set_ylabel", "set_title", "suptitle",
            "title", "xlabel", "ylabel", "text", "annotate",
        }
        for task_dir in (REPO_ROOT / "experiments" / "task1", REPO_ROOT / "experiments" / "task2"):
            self.assertTrue(task_dir.is_dir(), f"Missing {task_dir}")
            for py_file in task_dir.glob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        if node.func.attr in plot_methods:
                            for arg in list(node.args) + [kw.value for kw in node.keywords if kw.arg in {"label", "xlabel", "ylabel", "title"}]:
                                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                                    self.assertFalse(
                                        re.search(r"[\uac00-\ud7a3]", arg.value),
                                        f"Hangul found in matplotlib label in {py_file.name}: {arg.value!r}",
                                    )

        # Verify matplotlib Agg warning trap catches glyph issues and passes cleanly on English labels
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.plot([0, 1], [0, 1], label="Sample curve")
            ax.set(xlabel="Energy [eV]", ylabel="Density [m^-3]", title="Test English Figure")
            ax.legend()
            fig.canvas.draw()
            plt.close(fig)
        glyph_warns = [w for w in caught if _is_glyph_warning(w)]
        self.assertEqual(len(glyph_warns), 0, f"Unexpected glyph warnings: {glyph_warns}")

    def test_summary_json_no_external_deliverable_paths(self):
        for task_name in ("task1", "task2"):
            summary_path = REPO_ROOT / "results" / task_name / "summary.json"
            self.assertTrue(summary_path.is_file(), f"Missing {summary_path}")
            raw = summary_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            self.assertIsInstance(data, dict)
            self.assertNotIn("C:/Users/myoun/.codex/visualizations", raw,
                             f"{summary_path} must not store deliverables in external visualizations dir")

    def test_korean_reports_complete_and_epistemically_hygienic(self):
        placeholder_pattern = re.compile(r"\b(TODO|TBD|FIXME|XXX|PLACEHOLDER)\b|작성\s*예정|추후\s*작성", re.IGNORECASE)
        hangul_pattern = re.compile(r"[\uac00-\ud7a3]")

        for report_path in (TASK1_REPORT, TASK2_REPORT):
            self.assertTrue(report_path.is_file(), f"Missing report: {report_path}")
            text = report_path.read_text(encoding="utf-8")
            self.assertGreater(len(text), 4000, f"Report too short: {report_path}")
            hangul_count = len(hangul_pattern.findall(text))
            self.assertGreater(hangul_count, 500, f"Report lacks sufficient Korean prose: {report_path}")
            self.assertIsNone(
                placeholder_pattern.search(text),
                f"Placeholder marker found in {report_path}",
            )
            # Epistemic separation markers: analytic, numeric, approximate, indeterminable/limitations
            self.assertRegex(text, r"해석적|해석\s*증명", f"Missing analytic classification in {report_path}")
            self.assertRegex(text, r"수치적|수치\s*검증|수치\s*계산", f"Missing numeric classification in {report_path}")
            self.assertRegex(text, r"근사", f"Missing approximation discussion in {report_path}")
            self.assertRegex(text, r"결정\s*불가|미해결|한계|후속\s*연구", f"Missing indeterminable/open items in {report_path}")

        # Verify Task 2 report documents the Lagrangian +g Ampere-Maxwell sign correction
        t2_text = TASK2_REPORT.read_text(encoding="utf-8")
        self.assertRegex(t2_text, r"155행|부호\s*정정|\+g", "Task 2 report should document +g Ampere-Maxwell sign")

    def test_summary_figure_manifests_match_disk_and_plot_helpers_trap_glyphs(self):
        import importlib
        s1 = json.loads((REPO_ROOT / "results/task1/summary.json").read_text(encoding="utf-8"))
        s2 = json.loads((REPO_ROOT / "results/task2/summary.json").read_text(encoding="utf-8"))

        for fig_str in s1.get("generated_figure_files", []):
            p = Path(fig_str)
            if not p.is_absolute():
                p = REPO_ROOT / p
            self.assertTrue(p.resolve().is_relative_to(REPO_ROOT.resolve()))
            self.assertTrue(p.is_file(), f"Missing listed Task 1 figure: {p}")

        for fig_str in s2.get("figures_generated", []):
            p = REPO_ROOT / fig_str
            self.assertTrue(p.resolve().is_relative_to(REPO_ROOT.resolve()))
            self.assertTrue(p.is_file(), f"Missing listed Task 2 figure: {p}")

        rt1 = importlib.import_module("experiments.task1.run_task1")
        rt2 = importlib.import_module("experiments.task2.run_task2")
        self.assertTrue(callable(getattr(rt1, "_assert_no_matplotlib_glyph_warnings", None)))
        self.assertTrue(callable(getattr(rt2, "_save_figure_no_glyph_warnings", None)))

        # Verify Task 1 glyph trap helper raises on synthetic glyph warning and passes cleanly when empty
        self.assertEqual(rt1._assert_no_matplotlib_glyph_warnings([]), None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.warn("Glyph 44032 missing from font(s) DejaVu Sans.", UserWarning)
        with self.assertRaises(RuntimeError):
            rt1._assert_no_matplotlib_glyph_warnings(caught)


if __name__ == "__main__":
    unittest.main()
