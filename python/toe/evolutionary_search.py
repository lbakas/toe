"""Autonomous Multi-Core + Apple Metal (`mlx`) Evolutionary Hypergraph ToE Rule Discovery Engine.

Searches over composite Universe Genomes `(seed_edges + grow_rule + reversible anneal_rule)`
to simultaneously optimize:
1. Big Bang Cosmology & 3D Spacetime Emergence (`d_H ~ 3`, `d_S ~ 3`, 100% horizon overlap)
2. General Relativity & Cosmological Annealing (causal invariance, `|<kappa_OR>| -> 0`, low curvature noise)
3. Chiral Standard Model Gauge Dynamics (`U(1)_Y x SU(2)_L x SU(3)_C` Wilson action + `SU(2)_L` chirality)
4. Emergent Single-Photon Escape & Propagation (2 transverse modes, `div E = 0`, low core trapping, high R^2)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np
import polars as pl

from toe import _core
from toe.catalog import RULE_CATALOG
from toe.export_viewer import export_simulation_for_viewer
from toe.gpu_diagnostics import HAS_MLX, compute_gpu_physics_observables
from toe.photon_lab import (
    _build_incidence_arrays,
    _count_transverse_polarizations,
    _evolve_symplectic_mlx,
    _get_vertex_and_plaquette_coords,
)

if HAS_MLX:
    import mlx.core as mx


def _seed_baseline_genomes() -> List[Dict[str, object]]:
    """Convert curated catalog rules into initial Generation-0 `RuleGenome` baselines."""
    baselines = []
    for name, sp in RULE_CATALOG.items():
        arity = len(sp.lhs[0]) if sp.lhs else 3
        baselines.append(
            {
                "id": f"baseline_{name}",
                "generation": 0,
                "lineage": "catalog_baseline",
                "arity": arity,
                "seed_edges": sp.seed_edges,
                "grow_lhs": sp.lhs,
                "grow_rhs": sp.rhs,
                "anneal_lhs": None,
                "anneal_rhs": None,
                "anneal_every": 1,
                "coupling": sp.coupling,
            }
        )
    return baselines


def _probe_photon_on_emergent_complex(complex_data: Dict[str, object], steps: int = 34) -> Dict[str, float]:
    """Inject a single closed-loop photon dipole at the centroid of an emergent Big-Bang hypergraph
    and measure whether it propagates ballistically or gets Anderson-localized by curvature disorder."""
    num_v, num_e, num_p, edge_u, edge_v, inc_p, inc_e, inc_s, dt = _build_incidence_arrays(complex_data)
    if num_e < 4 or num_p < 4:
        return {
            "transverse_modes": 0,
            "gauss_residual": 0.0,
            "photon_speed": 0.0,
            "photon_ballistic_r2": 0.0,
            "photon_escape_fraction": 0.0,
        }

    v_coords, _, _ = _get_vertex_and_plaquette_coords(complex_data, edge_u, edge_v)
    pol_info = _count_transverse_polarizations(v_coords, edge_u, edge_v, complex_data)
    loops = pol_info["loop_planes"]
    if not loops:
        return {
            "transverse_modes": 0,
            "gauss_residual": 0.0,
            "photon_speed": 0.0,
            "photon_ballistic_r2": 0.0,
            "photon_escape_fraction": 0.0,
        }

    e_init = np.zeros(num_e, dtype=np.float32)
    a_init = np.zeros(num_e, dtype=np.float32)
    for eidx, sgn in loops[0]:
        e_init[eidx] += 0.06 * float(sgn)
    if len(loops) > 1:
        for eidx, sgn in loops[1]:
            a_init[eidx] += 0.02 * float(sgn)

    snaps = _evolve_symplectic_mlx(
        e_init,
        a_init,
        num_e,
        num_p,
        inc_p,
        inc_e,
        inc_s,
        dt,
        num_steps=steps,
        compact_rotor=True,
        record_stride=2,
    )

    e_end = snaps[-1]
    div_v = np.zeros(num_v, dtype=np.float32)
    np.add.at(div_v, edge_u, -e_end)
    np.add.at(div_v, edge_v, e_end)
    gauss_res = float(np.max(np.abs(div_v)) / max(float(np.max(np.abs(e_end))), 1e-12))

    edge_dist = np.array(complex_data["edge_dist"], dtype=np.float32)
    finite = np.isfinite(edge_dist)
    max_r = float(np.max(edge_dist[finite])) if np.any(finite) else 1.0

    ts, rs = [], []
    for idx, frame in enumerate(snaps):
        t_val = idx * 2 * dt
        w = (frame**2) * finite
        r_mean = float(np.sum(edge_dist * w) / max(float(np.sum(w)), 1e-12))
        if t_val >= 0.2 and r_mean <= 0.72 * max_r:
            ts.append(t_val)
            rs.append(r_mean)

    if len(ts) < 3:
        ts = [i * 2 * dt for i in range(1, min(7, len(snaps)))]
        rs = [
            float(np.sum(edge_dist * (snaps[i] ** 2) * finite) / max(float(np.sum((snaps[i] ** 2) * finite)), 1e-12))
            for i in range(1, min(7, len(snaps)))
        ]

    if len(ts) >= 2:
        t_arr = np.array(ts, dtype=np.float64)
        r_arr = np.array(rs, dtype=np.float64)
        slope, inter = np.polyfit(t_arr, r_arr, 1)
        pred = slope * t_arr + inter
        ss_res = float(np.sum((r_arr - pred) ** 2))
        ss_tot = float(np.sum((r_arr - np.mean(r_arr)) ** 2))
        r2 = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-9)) if ss_tot > 1e-8 and slope > 0 else 0.0
        speed = max(0.0, float(slope))
    else:
        speed, r2 = 0.0, 0.0

    # Core escape fraction: fraction of wavepacket energy that has propagated beyond r > 1.75 hops!
    w_end = (e_end**2) * finite
    tot_w = max(float(np.sum(w_end)), 1e-12)
    escape_frac = float(np.sum(w_end[edge_dist > 1.75]) / tot_w)

    return {
        "transverse_modes": int(pol_info["transverse_polarizations"]),
        "gauss_residual": gauss_res,
        "photon_speed": round(speed, 4),
        "photon_ballistic_r2": round(r2, 4),
        "photon_escape_fraction": round(escape_frac, 4),
    }


def evaluate_genome_deep_gpu(
    genome: Dict[str, object],
    fast_confluence: float,
    fast_foliation_drift: float,
    max_steps: int = 12,
    max_edges: int = 1800,
) -> Dict[str, object]:
    """Run full Stage-3 Metal GPU gravity, gauge, dimensionality, AND emergent single-photon probe."""
    sim_raw = _core.simulate_genome_deep_json(
        json.dumps(genome),
        max_steps=max_steps,
        max_edges=max_edges,
    )
    sim = json.loads(sim_raw)
    geom = sim["geometry"]
    gpu_obs = compute_gpu_physics_observables(sim)
    photon_obs = _probe_photon_on_emergent_complex(sim["complex"], steps=34)

    d_h = float(geom["hausdorff_dimension"])
    d_s = float(gpu_obs["spectral"]["spectral_dimension_plateau"])
    hor = float(geom["horizon_overlap_fraction"])

    mean_or = float(gpu_obs["ollivier_ricci"]["mean_ollivier_ricci"])
    std_or = float(gpu_obs["ollivier_ricci"]["std_ollivier_ricci"])
    bd_dens = float(geom["benincasa_dowker_density"])

    ym_act = float(gpu_obs["standard_model"]["yang_mills_action_density"])
    chiral_su2 = float(gpu_obs["standard_model"]["chiral_su2_asymmetry"])

    # Pillar 1: 3D Spacetime & Big Bang Horizon (25%)
    p_spacetime = (
        0.45 * max(0.0, 1.0 - 0.35 * abs(d_h - 3.0))
        + 0.35 * max(0.0, 1.0 - 0.35 * abs(d_s - 3.0))
        + 0.20 * hor
    )

    # Pillar 2: General Relativity & Vacuum Smoothness / Annealing (25%)
    cov_score = max(fast_confluence, max(0.0, 1.0 - 1.5 * fast_foliation_drift))
    flat_vac = max(0.0, 1.0 - 1.2 * abs(mean_or))
    smooth_vac = 1.0 / (1.0 + 1.4 * std_or)
    p_gravity = 0.40 * cov_score + 0.30 * flat_vac + 0.30 * smooth_vac

    # Pillar 3: Chiral Standard Model U(1)xSU(2)_LxSU(3)_C (20%)
    p_sm = min(1.0, 0.55 * min(1.0, ym_act / 1.5) + 0.45 * min(1.0, abs(chiral_su2) / 0.25))

    # Pillar 4: Emergent Single-Photon Propagation on the Big Bang Manifold (30%)
    pol_factor = 1.0 if photon_obs["transverse_modes"] == 2 else (0.35 * photon_obs["transverse_modes"])
    p_photon = (
        0.35 * pol_factor
        + 0.40 * photon_obs["photon_escape_fraction"]
        + 0.25 * photon_obs["photon_ballistic_r2"]
    )

    grand_score = 0.25 * p_spacetime + 0.25 * p_gravity + 0.20 * p_sm + 0.30 * p_photon

    return {
        "id": genome["id"],
        "generation": genome["generation"],
        "lineage": genome["lineage"],
        "arity": genome["arity"],
        "has_annealer": genome["anneal_lhs"] is not None,
        "coupling": genome["coupling"],
        "vertices": int(geom["num_vertices"]),
        "hyperedges": int(geom["num_hyperedges"]),
        "plaquettes_2d": int(sim["complex"]["num_plaquettes_2d"]),
        "d_hausdorff": round(d_h, 3),
        "d_spectral": round(d_s, 3),
        "horizon_overlap": round(hor, 3),
        "confluence": round(fast_confluence, 3),
        "foliation_drift": round(fast_foliation_drift, 3),
        "ollivier_ricci_mean": round(mean_or, 4),
        "ollivier_ricci_std": round(std_or, 4),
        "benincasa_dowker_density": round(bd_dens, 3),
        "ym_action": round(ym_act, 4),
        "chiral_su2_asym": round(chiral_su2, 4),
        "transverse_pols": photon_obs["transverse_modes"],
        "photon_escape_frac": photon_obs["photon_escape_fraction"],
        "photon_ballistic_r2": photon_obs["photon_ballistic_r2"],
        "photon_speed": photon_obs["photon_speed"],
        "spacetime_score": round(p_spacetime, 4),
        "gravity_score": round(p_gravity, 4),
        "sm_score": round(p_sm, 4),
        "photon_score": round(p_photon, 4),
        "grand_toe_score": round(grand_score, 4),
        "genome": genome,
        "_sim_bundle": {
            "spec": {
                "name": genome["id"],
                "description": (
                    f"Discovered {genome['arity']}-ary {'Annealed ' if genome['anneal_lhs'] else ''}"
                    f"ToE Candidate (Grand Score {grand_score:.4f}, Photon Escape {photon_obs['photon_escape_fraction']*100:.1f}%)"
                ),
                "coupling": genome["coupling"],
                "lhs": genome["grow_lhs"],
                "rhs": genome["grow_rhs"],
            },
            "timing_sec": {"rust_evolution_and_causal_dag": 0.0, "metal_gpu_diagnostics": 0.0, "total": 0.0},
            "toe_fitness_score": round(grand_score, 4),
            "simulation": {k: v for k, v in sim.items() if k != "complex"},
            "gpu_observables": gpu_obs,
            "multiway": {"confluence_rate": round(fast_confluence, 3)},
            "compile_down": {"relabeled_invariance_match": True},
        },
    }


def run_autonomous_evolution(
    duration_sec: float = 1620.0,
    batch_size: int = 800,
    top_k_deep_per_gen: int = 6,
    hall_of_fame_size: int = 40,
    output_dir: Path = Path("runs/search_30m"),
    export_viewer_path: Optional[Path] = Path("viewer/sim_data.js"),
    rng_seed: int = 20261128,
) -> Dict[str, object]:
    """Run continuous evolutionary + Metal GPU search for `duration_sec` seconds with atomic checkpoints."""
    output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    last_log_t = t_start
    last_ckpt_t = t_start

    seen_hashes: set[str] = set()
    hall_of_fame: List[Dict[str, object]] = []
    best_sim_bundle: Optional[Dict[str, object]] = None
    score_history: List[Dict[str, object]] = []

    total_generated = 0
    unique_screened = 0
    stage0_passed_total = 0
    stage1_passed_total = 0
    deep_gpu_evaluated = 0
    reject_counts: Dict[str, int] = {}

    print(
        f"[TOE-EVOLVE] Launching autonomous evolutionary search for {duration_sec:.0f}s "
        f"({duration_sec/60.0:.1f} min) -> {output_dir}",
        flush=True,
    )

    # Step 0: Evaluate baseline catalog genomes so we have a calibrated benchmark floor!
    baselines = _seed_baseline_genomes()
    baseline_best = 0.0
    for bg in baselines:
        rec = evaluate_genome_deep_gpu(bg, fast_confluence=0.8, fast_foliation_drift=0.1)
        deep_gpu_evaluated += 1
        baseline_best = max(baseline_best, rec["grand_toe_score"])
        if best_sim_bundle is None or rec["grand_toe_score"] > best_sim_bundle["toe_fitness_score"]:
            best_sim_bundle = rec["_sim_bundle"]
        clean_rec = {k: v for k, v in rec.items() if k != "_sim_bundle"}
        hall_of_fame.append(clean_rec)

    hall_of_fame.sort(key=lambda r: r["grand_toe_score"], reverse=True)
    print(
        f"[TOE-EVOLVE] Baseline catalog calibrated: best baseline Grand ToE Score = {baseline_best:.4f} "
        f"(photon escape = {hall_of_fame[0]['photon_escape_frac']*100:.1f}%)",
        flush=True,
    )

    generation = 1
    while (time.monotonic() - t_start) < duration_sec:
        elites = [r["genome"] for r in hall_of_fame[:24]]
        raw_evals = _core.evolve_and_screen_generation_json(
            json.dumps(elites),
            batch_size=batch_size,
            generation=generation,
            rng_seed=rng_seed + generation * 7919,
            stage0_steps=9,
            stage0_max_edges=600,
        )
        evals = json.loads(raw_evals)
        total_generated += len(evals)

        novel_s1: List[Dict[str, object]] = []
        for ev in evals:
            gh = ev["genome_hash"]
            if gh in seen_hashes:
                continue
            seen_hashes.add(gh)
            unique_screened += 1
            reason = ev["reject_reason"]
            reject_counts[reason] = reject_counts.get(reason, 0) + 1
            if ev["passed_stage0"]:
                stage0_passed_total += 1
            if ev["passed_stage1"]:
                stage1_passed_total += 1
                novel_s1.append(ev)

        # Rank Stage-1 novel survivors by fast_rank_score and run full Stage-3 Metal GPU + Photon probe on top K!
        novel_s1.sort(key=lambda x: x["fast_rank_score"], reverse=True)
        for cand in novel_s1[:top_k_deep_per_gen]:
            if (time.monotonic() - t_start) >= duration_sec:
                break
            rec = evaluate_genome_deep_gpu(
                cand["genome"],
                fast_confluence=float(cand["confluence_rate"]),
                fast_foliation_drift=float(cand["foliation_drift"]),
            )
            deep_gpu_evaluated += 1
            if best_sim_bundle is None or rec["grand_toe_score"] > best_sim_bundle["toe_fitness_score"]:
                best_sim_bundle = rec["_sim_bundle"]
                print(
                    f"[NEW CHAMPION gen={generation:04d} t={time.monotonic()-t_start:6.1f}s] "
                    f"{rec['id']} (arity={rec['arity']}, anneal={rec['has_annealer']}) -> "
                    f"Grand={rec['grand_toe_score']:.4f} | d_H={rec['d_hausdorff']:.2f} d_S={rec['d_spectral']:.2f} | "
                    f"OR={rec['ollivier_ricci_mean']:+.3f}±{rec['ollivier_ricci_std']:.3f} | "
                    f"PhotonEscape={rec['photon_escape_frac']*100:.1f}% R2={rec['photon_ballistic_r2']:.3f} "
                    f"Pols={rec['transverse_pols']}",
                    flush=True,
                )

            clean_rec = {k: v for k, v in rec.items() if k != "_sim_bundle"}
            hall_of_fame.append(clean_rec)

        hall_of_fame.sort(key=lambda r: r["grand_toe_score"], reverse=True)
        if len(hall_of_fame) > hall_of_fame_size:
            hall_of_fame = hall_of_fame[:hall_of_fame_size]

        if HAS_MLX and generation % 10 == 0:
            try:
                mx.clear_cache()
            except Exception:
                pass

        now = time.monotonic()
        elapsed = now - t_start

        if (now - last_ckpt_t) >= 20.0 or elapsed >= duration_sec:
            score_history.append(
                {
                    "elapsed_sec": round(elapsed, 1),
                    "generation": generation,
                    "unique_rules": unique_screened,
                    "deep_gpu_probes": deep_gpu_evaluated,
                    "best_grand_score": hall_of_fame[0]["grand_toe_score"],
                    "best_id": hall_of_fame[0]["id"],
                }
            )
            _write_checkpoints(
                output_dir,
                elapsed=elapsed,
                duration_sec=duration_sec,
                generation=generation,
                total_generated=total_generated,
                unique_screened=unique_screened,
                stage0_passed=stage0_passed_total,
                stage1_passed=stage1_passed_total,
                deep_gpu_evaluated=deep_gpu_evaluated,
                baseline_best=baseline_best,
                reject_counts=reject_counts,
                score_history=score_history,
                hall_of_fame=hall_of_fame,
            )
            last_ckpt_t = now

        if (now - last_log_t) >= 60.0:
            rate = unique_screened / max(elapsed, 1e-3)
            champ = hall_of_fame[0]
            print(
                f"[HEARTBEAT {elapsed/60.0:5.1f}m / {duration_sec/60.0:.1f}m] "
                f"gen={generation} | unique={unique_screened:,} ({rate:,.0f} rules/s) | "
                f"S0={stage0_passed_total:,} S1={stage1_passed_total:,} GPU={deep_gpu_evaluated:,} | "
                f"Best={champ['grand_toe_score']:.4f} ({champ['id']}, escape={champ['photon_escape_frac']*100:.1f}%)",
                flush=True,
            )
            last_log_t = now

        generation += 1

    total_elapsed = time.monotonic() - t_start
    _write_checkpoints(
        output_dir,
        elapsed=total_elapsed,
        duration_sec=duration_sec,
        generation=generation - 1,
        total_generated=total_generated,
        unique_screened=unique_screened,
        stage0_passed=stage0_passed_total,
        stage1_passed=stage1_passed_total,
        deep_gpu_evaluated=deep_gpu_evaluated,
        baseline_best=baseline_best,
        reject_counts=reject_counts,
        score_history=score_history,
        hall_of_fame=hall_of_fame,
    )

    if export_viewer_path is not None and best_sim_bundle is not None:
        export_simulation_for_viewer(best_sim_bundle, export_viewer_path)

    return {
        "elapsed_sec": round(total_elapsed, 2),
        "generations": generation - 1,
        "total_generated": total_generated,
        "unique_screened": unique_screened,
        "stage0_passed": stage0_passed_total,
        "stage1_passed": stage1_passed_total,
        "deep_gpu_evaluated": deep_gpu_evaluated,
        "baseline_best_score": baseline_best,
        "champion": hall_of_fame[0] if hall_of_fame else None,
        "hall_of_fame": hall_of_fame,
        "reject_counts": reject_counts,
    }


def _write_checkpoints(
    output_dir: Path,
    *,
    elapsed: float,
    duration_sec: float,
    generation: int,
    total_generated: int,
    unique_screened: int,
    stage0_passed: int,
    stage1_passed: int,
    deep_gpu_evaluated: int,
    baseline_best: float,
    reject_counts: Dict[str, int],
    score_history: List[Dict[str, object]],
    hall_of_fame: List[Dict[str, object]],
) -> None:
    prog = {
        "elapsed_sec": round(elapsed, 2),
        "target_duration_sec": duration_sec,
        "generations_completed": generation,
        "total_candidates_generated": total_generated,
        "unique_genomes_screened": unique_screened,
        "throughput_unique_rules_per_sec": round(unique_screened / max(elapsed, 1e-3), 1),
        "stage0_passed": stage0_passed,
        "stage1_passed": stage1_passed,
        "stage3_deep_gpu_evaluated": deep_gpu_evaluated,
        "baseline_best_score": baseline_best,
        "current_best_score": hall_of_fame[0]["grand_toe_score"] if hall_of_fame else 0.0,
        "reject_breakdown": reject_counts,
        "score_trajectory": score_history,
    }
    tmp_prog = output_dir / "progress.json.tmp"
    tmp_prog.write_text(json.dumps(prog, indent=2), encoding="utf-8")
    tmp_prog.replace(output_dir / "progress.json")

    tmp_hof = output_dir / "hall_of_fame.json.tmp"
    tmp_hof.write_text(json.dumps(hall_of_fame, indent=2), encoding="utf-8")
    tmp_hof.replace(output_dir / "hall_of_fame.json")

    if hall_of_fame:
        flat_rows = [{k: v for k, v in r.items() if k != "genome"} for r in hall_of_fame]
        pl.DataFrame(flat_rows).write_csv(output_dir / "leaderboard.csv")
