"""Task 1: Model A matter properties, physical scales, and energy storage.

Strictly isolated from Task 2 and acceptance tests. Uses package-relative imports
internally and provides idempotent sys.path bootstrapping for standalone execution.
"""

from . import model_a_physics, parameter_scan, droplet_and_eos, energy_storage

__all__ = [
    "model_a_physics",
    "parameter_scan",
    "droplet_and_eos",
    "energy_storage",
]
