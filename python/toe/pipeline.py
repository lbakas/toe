"""End-to-end 4-Stage Funnel Search & Universe Diagnostic Pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Dict, List, Optional, Sequence

import polars as pl

from toe import _core
from toe.catalog import RULE_CATALOG, UniverseSpec
from toe.gpu_diagnostics import compute_gpu_physics_observables


@dataclass
class FunnelConfig:
    stage0_steps: int = 8
    stage0_max_edges: int = 650
    min_confluence: float = 0.50
    stage2_steps: int = 10
    stage2_max_edges: int = 3500
    stage3_steps: int = 12
    stage3_max_edges: int = 6500
    target_spatial_dim: float = 3.0


def simulate_and_diagnose(
    spec: UniverseSpec,
    max_steps: Optional[int] = None,
    max_edges: Optional[int] = None,
    include_multiway: bool = True,
    include_compile_down: bool = True,
) -> Dict[str, object]:
    """Run full Rust evolution + Multiway + Metal GPU Diagnostics + Compile-Down check for a universe rule."""
    t0 = time.perf_counter()
    steps = max_steps if max_steps is not None else spec.recommended_steps
    edge_cap = max_edges if max_edges is not None else spec.recommended_max_edges

    raw_sim = _core.simulate_universe_json(
        spec.name,
        spec.lhs,
        spec.rhs,
        spec.seed_edges,
        coupling=spec.coupling,
        max_steps=steps,
        max_edges=edge_cap,
    )
    sim_data = json.loads(raw_sim)
    t_rust = time.perf_counter() - t0

    t1 = time.perf_counter()
    gpu_obs = compute_gpu_physics_observables(sim_data)
    t_gpu = time.perf_counter() - t1

    mw_data = None
    if include_multiway:
        mw_data = json.loads(
            _core.analyze_multiway_json(
                spec.name,
                spec.lhs,
                spec.rhs,
                spec.seed_edges,
                coupling=spec.coupling,
                max_depth=4,
                max_states_per_layer=48,
                max_branches_per_state=12,
            )
        )

    compile_down_data = None
    if include_compile_down and spec.coupling != "pure":
        compile_down_data = json.loads(
            _core.verify_compile_down_json(
                spec.name,
                spec.lhs,
                spec.rhs,
                spec.seed_edges,
                coupling=spec.coupling,
                steps=min(steps, 4),
            )
        )

    score = score_universe(sim_data["geometry"], gpu_obs, mw_data)

    return {
        "spec": {
            "name": spec.name,
            "description": spec.description,
            "coupling": spec.coupling,
            "lhs": spec.lhs,
            "rhs": spec.rhs,
        },
        "timing_sec": {
            "rust_evolution_and_causal_dag": round(t_rust, 4),
            "metal_gpu_diagnostics": round(t_gpu, 4),
            "total": round(time.perf_counter() - t0, 4),
        },
        "toe_fitness_score": round(score, 4),
        "simulation": sim_data,
        "gpu_observables": gpu_obs,
        "multiway": mw_data,
        "compile_down": compile_down_data,
    }


def score_universe(
    geom: Dict[str, object],
    gpu_obs: Dict[str, object],
    mw_data: Optional[Dict[str, object]],
    target_dim: float = 3.0,
) -> float:
    """Composite physics fitness score in [0, 1] across Big Bang, Gravity, and Standard Model criteria."""
    d_h = float(geom["hausdorff_dimension"])
    d_s = float(gpu_obs["spectral"]["spectral_dimension_plateau"])

    # 1. Dimensionality proximity to 3D spatial / 3-4D spectral
    dim_score = max(0.0, 1.0 - 0.35 * abs(d_h - target_dim) - 0.20 * abs(d_s - target_dim))

    # 2. Big Bang horizon connectedness & early expansion
    cosmology_score = (
        0.6 * float(geom["horizon_overlap_fraction"])
        + 0.4 * min(1.0, max(0.0, float(geom["early_expansion_rate"]) / 0.35))
    )

    # 3. Gravity: Causal invariance + bounded average vacuum Ollivier-Ricci scalar
    conf = float(mw_data["confluence_rate"]) if mw_data else 1.0
    mean_or = abs(float(gpu_obs["ollivier_ricci"]["mean_ollivier_ricci"]))
    gravity_score = 0.6 * conf + 0.4 * max(0.0, 1.0 - mean_or)

    # 4. Standard Model: Non-trivial gauge Yang-Mills action OR topological symmetry orbits + chiral asymmetry
    ym = float(gpu_obs["standard_model"]["yang_mills_action_density"])
    chiral = abs(float(gpu_obs["standard_model"]["chiral_su2_asymmetry"])) + abs(
        float(geom["chiral_cone_asymmetry"])
    )
    sym_orbits = float(geom["symmetry_orbit_ratio"])
    sm_score = min(1.0, 0.45 * min(1.0, ym / 0.8) + 0.35 * min(1.0, chiral) + 0.20 * sym_orbits)

    return 0.30 * dim_score + 0.25 * cosmology_score + 0.25 * gravity_score + 0.20 * sm_score


def run_four_stage_funnel(
    specs: Optional[Sequence[UniverseSpec]] = None,
    procedural_count: int = 18,
    coupling: str = "chiral_sm",
    config: Optional[FunnelConfig] = None,
) -> Dict[str, object]:
    """Execute the 4-Stage Funnel Search Pipeline across catalog + procedural candidate rules."""
    cfg = config or FunnelConfig()
    t_start = time.perf_counter()

    # Build candidate pool = catalog rules + procedural mutations
    candidate_Lookup: Dict[str, dict] = {}
    cand_list: List[dict] = []

    base_specs = list(specs) if specs is not None else list(RULE_CATALOG.values())
    for sp in base_specs:
        cdict = sp.to_funnel_candidate_dict()
        candidate_Lookup[sp.name] = cdict
        cand_list.append(cdict)

    if procedural_count > 0:
        # Ask Rust to screen procedural candidates in parallel too, or combine into one batch
        proc_screen = json.loads(
            _core.screen_rules_parallel_json(
                None,
                procedural_count=procedural_count,
                coupling=coupling,
                stage0_steps=cfg.stage0_steps,
                stage0_max_edges=cfg.stage0_max_edges,
                min_confluence=cfg.min_confluence,
            )
        )
    else:
        proc_screen = []

    cat_screen = json.loads(
        _core.screen_rules_parallel_json(
            json.dumps(cand_list),
            procedural_count=0,
            coupling=coupling,
            stage0_steps=cfg.stage0_steps,
            stage0_max_edges=cfg.stage0_max_edges,
            min_confluence=cfg.min_confluence,
        )
    )

    all_stage01 = cat_screen + proc_screen
    stage0_survivors = [r for r in all_stage01 if r["passed_stage0"]]
    stage1_survivors = [r for r in all_stage01 if r["passed_stage1"]]

    # Stage 2 & Stage 3: Deep GPU Geometry + Gravity + Standard Model evaluation on catalog survivors
    deep_rows = []
    spec_map = {sp.name: sp for sp in base_specs}

    for r in stage1_survivors:
        rname = r["rule_name"]
        if rname not in spec_map:
            # Procedural rules that passed Stage 1 get recorded with their Stage 1 metrics
            deep_rows.append(
                {
                    "rule_name": rname,
                    "coupling": coupling,
                    "stage_reached": 2,
                    "vertices": r["final_vertices"],
                    "hyperedges": r["final_edges"],
                    "d_hausdorff": round(r["hausdorff_dimension"], 3),
                    "d_spectral": None,
                    "confluence": round(r["confluence_rate"], 3),
                    "ollivier_ricci": None,
                    "benincasa_dowker_density": None,
                    "ym_action": None,
                    "chiral_su2_asym": None,
                    "compile_down_ok": None,
                    "toe_score": round(0.5 * r["confluence_rate"], 4),
                }
            )
            continue

        sp = spec_map[rname]
        # Stage 2 check: medium-scale run
        raw_s2 = json.loads(
            _core.simulate_universe_json(
                sp.name,
                sp.lhs,
                sp.rhs,
                sp.seed_edges,
                coupling=sp.coupling,
                max_steps=cfg.stage2_steps,
                max_edges=cfg.stage2_max_edges,
            )
        )
        d_h2 = float(raw_s2["geometry"]["hausdorff_dimension"])
        if not (1.5 <= d_h2 <= 5.5):
            continue

        # Stage 3 deep probe: Full evolution + Metal GPU Ollivier-Ricci + Spectral + SM Wilson + Compile-Down
        full_diag = simulate_and_diagnose(
            sp,
            max_steps=cfg.stage3_steps,
            max_edges=cfg.stage3_max_edges,
            include_multiway=True,
            include_compile_down=(sp.coupling != "pure"),
        )
        g = full_diag["simulation"]["geometry"]
        gpu = full_diag["gpu_observables"]
        cd = full_diag["compile_down"]

        deep_rows.append(
            {
                "rule_name": sp.name,
                "coupling": sp.coupling,
                "stage_reached": 3,
                "vertices": g["num_vertices"],
                "hyperedges": g["num_hyperedges"],
                "d_hausdorff": round(g["hausdorff_dimension"], 3),
                "d_spectral": round(gpu["spectral"]["spectral_dimension_plateau"], 3),
                "confluence": round(full_diag["multiway"]["confluence_rate"], 3),
                "ollivier_ricci": round(gpu["ollivier_ricci"]["mean_ollivier_ricci"], 4),
                "benincasa_dowker_density": round(g["benincasa_dowker_density"], 3),
                "ym_action": round(gpu["standard_model"]["yang_mills_action_density"], 4),
                "chiral_su2_asym": round(gpu["standard_model"]["chiral_su2_asymmetry"], 4),
                "compile_down_ok": bool(cd["relabeled_invariance_match"]) if cd else True,
                "toe_score": full_diag["toe_fitness_score"],
            }
        )

    df = (
        pl.DataFrame(deep_rows).sort("toe_score", descending=True)
        if deep_rows
        else pl.DataFrame()
    )

    return {
        "elapsed_sec": round(time.perf_counter() - t_start, 4),
        "total_candidates": len(all_stage01),
        "stage0_passed": len(stage0_survivors),
        "stage1_passed": len(stage1_survivors),
        "stage3_evaluated": sum(1 for r in deep_rows if r["stage_reached"] == 3),
        "stage01_details": all_stage01,
        "leaderboard": df,
    }
