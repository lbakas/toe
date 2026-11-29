"""TOE: Hybrid Rust + Apple Metal (MLX) Hypergraph Physics Engine."""

from toe.catalog import RULE_CATALOG, UniverseSpec, get_rule_spec
from toe.gpu_diagnostics import compute_gpu_physics_observables, metal_available
from toe.photon_lab import (
    export_photon_viewer_bundle,
    run_photon_rule_search,
    run_photon_verification,
)
from toe.pipeline import FunnelConfig, run_four_stage_funnel, simulate_and_diagnose

__all__ = [
    "RULE_CATALOG",
    "UniverseSpec",
    "get_rule_spec",
    "compute_gpu_physics_observables",
    "metal_available",
    "export_photon_viewer_bundle",
    "run_photon_rule_search",
    "run_photon_verification",
    "FunnelConfig",
    "run_four_stage_funnel",
    "simulate_and_diagnose",
]
