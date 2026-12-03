"""Independent black-box acceptance and integrity tests for Thaumion Task 1 and Task 2."""

from pathlib import Path
import sys

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
EXPERIMENTS_DIR = REPO_ROOT / "experiments"


def ensure_repo_paths() -> None:
    """Idempotently ensure REPO_ROOT and experiments/ are on sys.path."""
    for path_str in (str(REPO_ROOT), str(EXPERIMENTS_DIR)):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


ensure_repo_paths()
