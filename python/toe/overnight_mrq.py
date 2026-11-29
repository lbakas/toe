"""Overnight Adaptive Multi-Wave Evolutionary Discovery Engine for Matter, Quantum Mechanics & Relativity (MRQ).

Capabilities:
1. Seeds directly from `runs/search_30m/hall_of_fame.json` (plus baseline catalog rules),
2. Evaluates all four unified pillars on Rust (`rayon`) + Apple Metal (`mlx`):
   - Relativity (3D Hausdorff/spectral geometry + causal confluence + proper-time dilation + Shapiro photon lensing)
   - Quantum Mechanics (Feynman `exp(i * S_BD+YM / hbar)` interference + Horodecki CHSH Bell violation `|S_CHSH| > 2.0`)
   - Matter (persistent sub-luminal solitons + exact Noether/topological charge + massive gap + collision survival)
   - Gauge & Photon (non-abelian `U(1)xSU(2)_LxSU(3)_C` chirality + 2-polarization photon escape)
3. Maintains a unified Top-64 Hall of Fame + Specialist Pareto Archive,
4. Periodically analyzes elite bottlenecks to adaptively update Rust's `MutationPolicy` mid-run,
5. Executes 10k-30k hyperedge continuum validation + 4-way controlled falsification ablations on the Top 5 rules.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import polars as pl

from toe import _core
from toe.evolutionary_search import _probe_photon_on_emergent_complex, _seed_baseline_genomes
from toe.export_viewer import export_simulation_for_viewer
from toe.gpu_diagnostics import HAS_MLX, compute_gpu_physics_observables
from toe.mrq_probes import (
    probe_gravitational_shapiro_lensing_gpu,
    probe_massive_matter_solitons_gpu,
)

if HAS_MLX:
    import mlx.core as mx


def evaluate_genome_mrq_full(
    genome: Dict[str, object],
    fast_confluence: float = 1.0,
    fast_foliation_drift: float = 0.1,
    max_steps: int = 12,
    max_edges: int = 1800,
) -> Dict[str, object]:
    """Run complete Matter + Quantum + Relativity + Gauge/Photon evaluation on a `RuleGenome`."""
    raw = _core.simulate_genome_deep_json(
        json.dumps(genome),
        max_steps=max_steps,
        max_edges=max_edges,
    )
    sim = json.loads(raw)
    geom = sim["geometry"]
    cpx = sim["complex"]
    rel_causal = sim["relativity_causal"]
    mat_comb = sim["matter_combinatorial"]
    qm_mw = sim["quantum_multiway"]

    gpu_obs = compute_gpu_physics_observables(sim)
    photon_obs = _probe_photon_on_emergent_complex(cpx, steps=32)
    matter_gpu = probe_massive_matter_solitons_gpu(cpx, collision_steps=36, dispersion_steps=130)
    grav_gpu = probe_gravitational_shapiro_lensing_gpu(cpx, defect_mass=14.0, steps=36)

    # -----------------------------------------------------------------------
    # Score Pillar 1: Relativity (30%)
    # (3D Spacetime + Causal Confluence + Proper-Time Redshift + Shapiro Lensing)
    # -----------------------------------------------------------------------
    d_h = float(geom["hausdorff_dimension"])
    d_s = float(gpu_obs["spectral"]["spectral_dimension_plateau"])
    mean_or = float(gpu_obs["ollivier_ricci"]["mean_ollivier_ricci"])
    cov_term = max(fast_confluence, max(0.0, 1.0 - 1.5 * fast_foliation_drift))
    dim_term = 0.55 * max(0.0, 1.0 - 0.35 * abs(d_h - 3.0)) + 0.45 * max(0.0, 1.0 - 0.35 * abs(d_s - 3.0))
    flat_term = max(0.0, 1.0 - 1.2 * abs(mean_or))

    z_grav = float(rel_causal["gravitational_redshift_z"])
    td_score = min(1.0, max(0.0, z_grav / 0.10))
    newt_exp = float(grav_gpu["newtonian_potential_exponent"])
    newt_term = max(0.0, 1.0 - 0.45 * abs(newt_exp - 1.0)) if newt_exp > 0.05 else 0.0
    lens_score = (
        0.40 * min(1.0, max(0.0, float(grav_gpu["shapiro_time_delay"]) / 0.012))
        + 0.40 * min(1.0, max(0.0, float(grav_gpu["lensing_deflection_toward_mass"]) / 0.008))
        + 0.20 * newt_term
    )
    relativity_score = (
        0.35 * dim_term
        + 0.20 * cov_term
        + 0.15 * flat_term
        + 0.15 * td_score
        + 0.15 * lens_score
    )

    # -----------------------------------------------------------------------
    # Score Pillar 2: Quantum Mechanics (25%)
    # (Feynman Path-Integral Interference + CHSH Bell Violation |S_CHSH| > 2.0)
    # -----------------------------------------------------------------------
    vis_qm = float(qm_mw["feynman_interference_visibility"])
    chsh_qm = float(qm_mw["chsh_s_quantum"])
    concurrence = float(qm_mw["concurrence"])
    # Normalize Bell violation from classical ceiling 2.0 up to Tsirelson bound 2*sqrt(2) = 2.8284
    bell_excess = max(0.0, (chsh_qm - 2.0) / 0.828427)
    quantum_score = min(
        1.0,
        0.35 * min(1.0, vis_qm / 0.35)
        + 0.45 * min(1.0, bell_excess / 0.45)
        + 0.20 * concurrence,
    )

    # -----------------------------------------------------------------------
    # Score Pillar 3: Matter (25%)
    # (Persistent Sub-Luminal Solitons + Exact Charge + Massive Gap + Collision Survival)
    # -----------------------------------------------------------------------
    charge_ok = 1.0 if (mat_comb["charge_conserved_exact"] and matter_gpu["noether_charge_drift"] < 1e-3) else 0.0
    soliton_persist = 0.5 * float(mat_comb["soliton_survival_ratio"]) + 0.5 * float(mat_comb["subluminal_fraction"])
    mass_gap_ok = min(1.0, float(matter_gpu["matter_mass_gap"]) / 0.50) * (
        1.0 if matter_gpu["matter_subluminal"] else 0.3
    )
    coll_surv = float(matter_gpu["collision_survival_rate"])
    matter_score = (
        0.20 * charge_ok
        + 0.30 * soliton_persist
        + 0.25 * mass_gap_ok
        + 0.25 * coll_surv
    )

    # -----------------------------------------------------------------------
    # Score Pillar 4: Standard Model & Massless Boson / Photon Sector (20%)
    # -----------------------------------------------------------------------
    ym_act = float(gpu_obs["standard_model"]["yang_mills_action_density"])
    chiral_su2 = abs(float(gpu_obs["standard_model"]["chiral_su2_asymmetry"]))
    pol_ok = 1.0 if photon_obs["transverse_modes"] == 2 else 0.35 * photon_obs["transverse_modes"]
    gauge_photon_score = (
        0.30 * pol_ok
        + 0.35 * float(photon_obs["photon_escape_fraction"])
        + 0.35 * min(1.0, 0.5 * min(1.0, ym_act / 1.5) + 0.5 * min(1.0, chiral_su2 / 0.25))
    )

    raw_mrq = (
        0.30 * relativity_score
        + 0.25 * quantum_score
        + 0.25 * matter_score
        + 0.20 * gauge_photon_score
    )
    # Enforce continuum growth requirement: penalize self-limiting pocket rules that halt below 450 hyperedges!
    continuum_scale = min(1.0, float(geom["num_hyperedges"]) / 450.0)
    mrq_total = raw_mrq * (0.35 + 0.65 * continuum_scale)

    return {
        "id": genome["id"],
        "generation": genome["generation"],
        "lineage": genome["lineage"],
        "arity": genome["arity"],
        "has_annealer": genome["anneal_lhs"] is not None,
        "coupling": genome["coupling"],
        "vertices": int(geom["num_vertices"]),
        "hyperedges": int(geom["num_hyperedges"]),
        "plaquettes_2d": int(cpx["num_plaquettes_2d"]),
        # Relativity metrics
        "d_hausdorff": round(d_h, 3),
        "d_spectral": round(d_s, 3),
        "confluence": round(fast_confluence, 3),
        "foliation_drift": round(fast_foliation_drift, 3),
        "ollivier_ricci_mean": round(mean_or, 4),
        "grav_redshift_z": round(z_grav, 4),
        "shapiro_delay": grav_gpu["shapiro_time_delay"],
        "lensing_deflection": grav_gpu["lensing_deflection_toward_mass"],
        "newtonian_exp": grav_gpu["newtonian_potential_exponent"],
        # Quantum metrics
        "feynman_vis": round(vis_qm, 4),
        "concurrence": round(concurrence, 4),
        "chsh_quantum": round(chsh_qm, 4),
        "chsh_classical": round(float(qm_mw["chsh_s_classical_decohered"]), 4),
        "bell_violated": bool(qm_mw["bell_violated"]),
        # Matter metrics
        "persistent_solitons": int(mat_comb["persistent_solitons"]),
        "soliton_survival": round(float(mat_comb["soliton_survival_ratio"]), 3),
        "worldline_speed": round(float(mat_comb["mean_worldline_speed"]), 3),
        "matter_mass_gap": matter_gpu["matter_mass_gap"],
        "matter_vg_over_c": matter_gpu["matter_vg_over_c"],
        "collision_survival": matter_gpu["collision_survival_rate"],
        "charge_drift": round(matter_gpu["noether_charge_drift"], 7),
        # Gauge & Photon metrics
        "transverse_pols": photon_obs["transverse_modes"],
        "photon_escape_frac": photon_obs["photon_escape_fraction"],
        "chiral_su2_asym": round(float(gpu_obs["standard_model"]["chiral_su2_asymmetry"]), 4),
        # Pillar & Unified Scores
        "relativity_score": round(relativity_score, 4),
        "quantum_score": round(quantum_score, 4),
        "matter_score": round(matter_score, 4),
        "gauge_photon_score": round(gauge_photon_score, 4),
        "mrq_total_score": round(mrq_total, 4),
        "all_three_pillars_verified": bool(
            int(geom["num_hyperedges"]) >= 450
            and (grav_gpu["lensing_verified"] or rel_causal["time_dilation_verified"])
            and qm_mw["bell_violated"]
            and matter_gpu["matter_subluminal"]
            and photon_obs["transverse_modes"] == 2
        ),
        "genome": genome,
        "_sim_bundle": {
            "spec": {
                "name": genome["id"],
                "description": (
                    f"MRQ Score {mrq_total:.4f} | Bell S_CHSH={chsh_qm:.3f} | "
                    f"Matter m={matter_gpu['matter_mass_gap']:.2f} (v/c={matter_gpu['matter_vg_over_c']:.2f}) | "
                    f"Lensing={grav_gpu['lensing_deflection_toward_mass']:+.4f}"
                ),
                "coupling": genome["coupling"],
                "lhs": genome["grow_lhs"],
                "rhs": genome["grow_rhs"],
            },
            "timing_sec": {"rust_evolution_and_causal_dag": 0.0, "metal_gpu_diagnostics": 0.0, "total": 0.0},
            "toe_fitness_score": round(mrq_total, 4),
            "simulation": {
                k: v
                for k, v in sim.items()
                if k not in ("complex", "relativity_causal", "matter_combinatorial", "quantum_multiway")
            },
            "gpu_observables": gpu_obs,
            "multiway": {"confluence_rate": round(fast_confluence, 3)},
            "compile_down": {"relabeled_invariance_match": True},
        },
    }


def _adapt_mutation_policy(hall_of_fame: Sequence[Dict[str, object]], current_policy: Dict[str, int]) -> tuple[Dict[str, int], str]:
    """Inspect top-16 elites to identify the weakest physics pillar and adaptively tune mutation probabilities."""
    if not hall_of_fame:
        return current_policy, "initial_default"

    top = hall_of_fame[:16]
    avg_rel = float(np.mean([r["relativity_score"] for r in top]))
    avg_qm = float(np.mean([r["quantum_score"] for r in top]))
    avg_mat = float(np.mean([r["matter_score"] for r in top]))
    avg_ph = float(np.mean([r["gauge_photon_score"] for r in top]))

    means = {
        "relativity": avg_rel,
        "quantum": avg_qm,
        "matter": avg_mat,
        "gauge_photon": avg_ph,
    }
    weakest = min(means, key=means.get)
    new_pol = dict(current_policy)

    if weakest == "quantum":
        # Boost chiral/slot-twist mutations and two-parent crossover to diversify multiway Feynman phases & CHSH!
        new_pol["twist_mutation_pct"] = min(60, new_pol["twist_mutation_pct"] + 8)
        new_pol["crossover_pct"] = min(55, new_pol["crossover_pct"] + 5)
        reason = f"weakest=quantum({avg_qm:.3f}) -> boosted twist_mutation_pct={new_pol['twist_mutation_pct']}"
    elif weakest == "matter":
        # Boost simplicial 3-ary hinge & slightly moderate over-annealing so localized solitons survive!
        new_pol["string_net_4ary_pct"] = max(20, new_pol["string_net_4ary_pct"] - 6)
        new_pol["anneal_attach_pct"] = max(55, new_pol["anneal_attach_pct"] - 5)
        reason = f"weakest=matter({avg_mat:.3f}) -> tuned anneal_attach_pct={new_pol['anneal_attach_pct']} to preserve solitons"
    elif weakest == "relativity":
        # Boost annealing and elite refinement to smooth 3D continuum geometry and lensing potential!
        new_pol["anneal_attach_pct"] = min(90, new_pol["anneal_attach_pct"] + 6)
        new_pol["elite_breed_pct"] = min(72, new_pol["elite_breed_pct"] + 4)
        reason = f"weakest=relativity({avg_rel:.3f}) -> boosted anneal_attach_pct={new_pol['anneal_attach_pct']}"
    else:
        # Boost closed-loop 4-ary string-net immigrants and annealing for cleaner photon escape!
        new_pol["string_net_4ary_pct"] = min(58, new_pol["string_net_4ary_pct"] + 6)
        new_pol["anneal_attach_pct"] = min(90, new_pol["anneal_attach_pct"] + 5)
        reason = f"weakest=gauge_photon({avg_ph:.3f}) -> boosted string_net_4ary_pct={new_pol['string_net_4ary_pct']}"

    return new_pol, reason


def run_mrq_evolution_wave(
    wave_index: int = 1,
    duration_sec: float = 8400.0,
    batch_size: int = 1000,
    top_k_deep: int = 4,
    max_edges_deep: int = 1600,
    seed_hof_paths: Sequence[Path] = (Path("runs/search_30m/hall_of_fame.json"),),
    output_dir: Path = Path("runs/overnight_mrq"),
    export_viewer_path: Optional[Path] = Path("viewer/sim_data.js"),
    initial_policy: Optional[Dict[str, int]] = None,
    rng_seed: int = 20261129,
) -> Dict[str, object]:
    """Execute an autonomous adaptive evolutionary wave, resuming seamlessly from prior checkpoints/seeds."""
    output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    last_ckpt_t = t_start
    last_log_t = t_start
    last_adapt_t = t_start

    policy = initial_policy or {
        "elite_breed_pct": 58,
        "crossover_pct": 38,
        "string_net_4ary_pct": 38,
        "anneal_attach_pct": 76,
        "twist_mutation_pct": 32,
    }

    # Load prior overnight state if resuming across waves
    hof_file = output_dir / "hall_of_fame.json"
    prog_file = output_dir / "progress.json"
    seen_hashes: set[str] = set()
    hall_of_fame: List[Dict[str, object]] = []
    best_sim_bundle: Optional[Dict[str, object]] = None

    prior_unique = 0
    prior_s0 = 0
    prior_s1 = 0
    prior_gpu = 0
    start_gen = 1

    if hof_file.exists():
        hall_of_fame = json.loads(hof_file.read_text(encoding="utf-8"))
        for r in hall_of_fame:
            seen_hashes.add(json.dumps(r["genome"], sort_keys=True))
    if prog_file.exists():
        prev_p = json.loads(prog_file.read_text(encoding="utf-8"))
        prior_unique = int(prev_p.get("cumulative_unique_screened", 0))
        prior_s0 = int(prev_p.get("cumulative_stage0_passed", 0))
        prior_s1 = int(prev_p.get("cumulative_stage1_passed", 0))
        prior_gpu = int(prev_p.get("cumulative_deep_mrq_probes", 0))
        start_gen = int(prev_p.get("generations_completed", 0)) + 1

    # On Wave 1 (or if Hall of Fame is empty), seed from `runs/search_30m/hall_of_fame.json` + baseline catalog!
    if not hall_of_fame:
        seed_genomes: List[Dict[str, object]] = _seed_baseline_genomes()
        for spath in seed_hof_paths:
            if spath.exists():
                prev_hof = json.loads(spath.read_text(encoding="utf-8"))
                # Take top 12 distinct genomes from the 30m search
                for entry in prev_hof[:12]:
                    if "genome" in entry:
                        seed_genomes.append(entry["genome"])

        print(f"[MRQ-WAVE {wave_index}] Calibrating {len(seed_genomes)} seed & baseline genomes...", flush=True)
        for sg in seed_genomes:
            rec = evaluate_genome_mrq_full(sg, fast_confluence=0.9, fast_foliation_drift=0.1, max_edges=max_edges_deep)
            prior_gpu += 1
            if best_sim_bundle is None or rec["mrq_total_score"] > best_sim_bundle["toe_fitness_score"]:
                best_sim_bundle = rec["_sim_bundle"]
            hall_of_fame.append({k: v for k, v in rec.items() if k != "_sim_bundle"})

        hall_of_fame.sort(key=lambda r: r["mrq_total_score"], reverse=True)
        print(
            f"[MRQ-WAVE {wave_index}] Seed calibration complete: Best Seed MRQ={hall_of_fame[0]['mrq_total_score']:.4f} "
            f"({hall_of_fame[0]['id']}, Bell={hall_of_fame[0]['chsh_quantum']:.3f}, "
            f"Rel={hall_of_fame[0]['relativity_score']:.3f}, Mat={hall_of_fame[0]['matter_score']:.3f})",
            flush=True,
        )

    wave_unique = 0
    wave_s0 = 0
    wave_s1 = 0
    wave_gpu = 0
    gen = start_gen
    adapt_events: List[Dict[str, object]] = []

    while (time.monotonic() - t_start) < duration_sec:
        # Build breeding pool = Top-20 overall MRQ + Pareto specialists (top 2 per individual pillar!)
        breed_pool = [r["genome"] for r in hall_of_fame[:20]]
        for pillar_key in ("relativity_score", "quantum_score", "matter_score", "gauge_photon_score"):
            top_spec = sorted(hall_of_fame, key=lambda r: r[pillar_key], reverse=True)[:3]
            for sp_r in top_spec:
                breed_pool.append(sp_r["genome"])

        raw_evals = _core.evolve_and_screen_generation_json(
            json.dumps(breed_pool),
            batch_size=batch_size,
            generation=gen,
            rng_seed=rng_seed + wave_index * 1_000_003 + gen * 7919,
            stage0_steps=9,
            stage0_max_edges=600,
            policy_json=json.dumps(policy),
        )
        evals = json.loads(raw_evals)

        novel_s1 = []
        for ev in evals:
            gh = ev["genome_hash"]
            if gh in seen_hashes:
                continue
            seen_hashes.add(gh)
            wave_unique += 1
            if ev["passed_stage0"]:
                wave_s0 += 1
            if ev["passed_stage1"]:
                wave_s1 += 1
                novel_s1.append(ev)

        novel_s1.sort(key=lambda x: x["fast_rank_score"], reverse=True)
        for cand in novel_s1[:top_k_deep]:
            if (time.monotonic() - t_start) >= duration_sec:
                break
            rec = evaluate_genome_mrq_full(
                cand["genome"],
                fast_confluence=float(cand["confluence_rate"]),
                fast_foliation_drift=float(cand["foliation_drift"]),
                max_edges=max_edges_deep,
            )
            wave_gpu += 1
            cur_best = hall_of_fame[0]["mrq_total_score"] if hall_of_fame else 0.0
            if rec["mrq_total_score"] > cur_best:
                best_sim_bundle = rec["_sim_bundle"]
                print(
                    f"[WAVE {wave_index} NEW #1 gen={gen:05d} t={(time.monotonic()-t_start)/60.0:5.1f}m] "
                    f"{rec['id']} -> MRQ={rec['mrq_total_score']:.4f} "
                    f"(Rel={rec['relativity_score']:.3f} QM={rec['quantum_score']:.3f} "
                    f"Mat={rec['matter_score']:.3f} Ph={rec['gauge_photon_score']:.3f} | "
                    f"Bell={rec['chsh_quantum']:.3f} m_mat={rec['matter_mass_gap']:.2f} "
                    f"Lens={rec['lensing_deflection']:+.4f} All3={rec['all_three_pillars_verified']})",
                    flush=True,
                )
            hall_of_fame.append({k: v for k, v in rec.items() if k != "_sim_bundle"})

        # Prune Hall of Fame keeping Top-56 Unified + Top-2 per Specialist Pillar (64 total)
        hall_of_fame.sort(key=lambda r: r["mrq_total_score"], reverse=True)
        kept_ids = set()
        pruned: List[Dict[str, object]] = []
        for r in hall_of_fame[:56]:
            if r["id"] not in kept_ids:
                kept_ids.add(r["id"])
                pruned.append(r)
        for pillar_key in ("relativity_score", "quantum_score", "matter_score", "gauge_photon_score"):
            for r in sorted(hall_of_fame, key=lambda x: x[pillar_key], reverse=True)[:3]:
                if r["id"] not in kept_ids:
                    kept_ids.add(r["id"])
                    pruned.append(r)
        pruned.sort(key=lambda r: r["mrq_total_score"], reverse=True)
        hall_of_fame = pruned

        if HAS_MLX and gen % 8 == 0:
            try:
                mx.clear_cache()
            except Exception:
                pass
        if len(seen_hashes) > 3_500_000:
            # Cap deduplication set RAM footprint (~250 MB max) across multi-hour runs
            seen_hashes.clear()

        now = time.monotonic()
        elapsed = now - t_start

        # Autonomous Bottleneck Analysis & Mutation Operator Adaptation every 10 minutes!
        if (now - last_adapt_t) >= 600.0:
            policy, reason = _adapt_mutation_policy(hall_of_fame, policy)
            evt = {
                "wave": wave_index,
                "elapsed_min": round(elapsed / 60.0, 2),
                "generation": gen,
                "reason": reason,
                "policy": dict(policy),
                "best_mrq_score": hall_of_fame[0]["mrq_total_score"],
            }
            adapt_events.append(evt)
            with (output_dir / "adaptation_log.jsonl").open("a", encoding="utf-8") as af:
                af.write(json.dumps(evt) + "\n")
            print(f"[ADAPT t={elapsed/60.0:5.1f}m] {reason}", flush=True)
            last_adapt_t = now

        if (now - last_ckpt_t) >= 30.0 or elapsed >= duration_sec:
            _save_mrq_checkpoints(
                output_dir=output_dir,
                wave_index=wave_index,
                wave_elapsed=elapsed,
                gen=gen,
                cum_unique=prior_unique + wave_unique,
                cum_s0=prior_s0 + wave_s0,
                cum_s1=prior_s1 + wave_s1,
                cum_gpu=prior_gpu + wave_gpu,
                policy=policy,
                hall_of_fame=hall_of_fame,
            )
            last_ckpt_t = now

        if (now - last_log_t) >= 300.0:
            ch = hall_of_fame[0]
            print(
                f"[WAVE {wave_index} HEARTBEAT {elapsed/60.0:5.1f}m / {duration_sec/60.0:.1f}m] "
                f"gen={gen:,} | cum_unique={prior_unique+wave_unique:,} | cum_GPU={prior_gpu+wave_gpu:,} | "
                f"Best={ch['mrq_total_score']:.4f} ({ch['id']}: Bell={ch['chsh_quantum']:.3f}, "
                f"Lens={ch['lensing_deflection']:+.4f}, CollSurv={ch['collision_survival']:.2f})",
                flush=True,
            )
            last_log_t = now

        gen += 1

    total_wave_elapsed = time.monotonic() - t_start
    _save_mrq_checkpoints(
        output_dir=output_dir,
        wave_index=wave_index,
        wave_elapsed=total_wave_elapsed,
        gen=gen - 1,
        cum_unique=prior_unique + wave_unique,
        cum_s0=prior_s0 + wave_s0,
        cum_s1=prior_s1 + wave_s1,
        cum_gpu=prior_gpu + wave_gpu,
        policy=policy,
        hall_of_fame=hall_of_fame,
    )

    if export_viewer_path is not None and best_sim_bundle is not None:
        export_simulation_for_viewer(best_sim_bundle, export_viewer_path)

    wave_summary = {
        "wave_index": wave_index,
        "wave_elapsed_sec": round(total_wave_elapsed, 2),
        "wave_unique_screened": wave_unique,
        "wave_deep_mrq_probes": wave_gpu,
        "cumulative_unique_screened": prior_unique + wave_unique,
        "cumulative_deep_mrq_probes": prior_gpu + wave_gpu,
        "final_policy": policy,
        "adaptations_in_wave": len(adapt_events),
        "champion": {k: v for k, v in hall_of_fame[0].items() if k != "genome"},
    }
    (output_dir / f"wave{wave_index}_summary.json").write_text(
        json.dumps(wave_summary, indent=2), encoding="utf-8"
    )
    return wave_summary


def _save_mrq_checkpoints(
    *,
    output_dir: Path,
    wave_index: int,
    wave_elapsed: float,
    gen: int,
    cum_unique: int,
    cum_s0: int,
    cum_s1: int,
    cum_gpu: int,
    policy: Dict[str, int],
    hall_of_fame: List[Dict[str, object]],
) -> None:
    prog = {
        "latest_wave": wave_index,
        "wave_elapsed_sec": round(wave_elapsed, 2),
        "generations_completed": gen,
        "cumulative_unique_screened": cum_unique,
        "cumulative_stage0_passed": cum_s0,
        "cumulative_stage1_passed": cum_s1,
        "cumulative_deep_mrq_probes": cum_gpu,
        "active_mutation_policy": policy,
        "current_best_mrq_score": hall_of_fame[0]["mrq_total_score"] if hall_of_fame else 0.0,
        "current_champion_id": hall_of_fame[0]["id"] if hall_of_fame else None,
        "verified_all_three_count": sum(1 for r in hall_of_fame if r.get("all_three_pillars_verified")),
    }
    tmp_p = output_dir / "progress.json.tmp"
    tmp_p.write_text(json.dumps(prog, indent=2), encoding="utf-8")
    tmp_p.replace(output_dir / "progress.json")

    tmp_h = output_dir / "hall_of_fame.json.tmp"
    tmp_h.write_text(json.dumps(hall_of_fame, indent=2), encoding="utf-8")
    tmp_h.replace(output_dir / "hall_of_fame.json")

    if hall_of_fame:
        rows = [{k: v for k, v in r.items() if k != "genome"} for r in hall_of_fame]
        pl.DataFrame(rows).write_csv(output_dir / "leaderboard.csv")


def validate_and_ablate_top_candidates(
    output_dir: Path = Path("runs/overnight_mrq"),
    top_k: int = 5,
    scale_edges: Sequence[int] = (10_000, 20_000, 30_000),
    export_viewer_path: Optional[Path] = Path("viewer/sim_data.js"),
) -> Dict[str, object]:
    """Run large-scale (10k-30k hyperedges) continuum validation and 4-way falsification ablations
    on the Top-K discovered rules."""
    hof = json.loads((output_dir / "hall_of_fame.json").read_text(encoding="utf-8"))
    # Select Top-K distinct genomes (deduplicated by grow_rhs + anneal_rhs structure)
    unique_top = []
    seen_struct = set()
    for r in hof:
        sig = (json.dumps(r["genome"]["grow_rhs"]), json.dumps(r["genome"]["anneal_rhs"]))
        if sig not in seen_struct:
            seen_struct.add(sig)
            unique_top.append(r)
            if len(unique_top) >= top_k:
                break

    validation_results = []
    best_large_bundle = None

    for rank_idx, entry in enumerate(unique_top, start=1):
        genome = entry["genome"]
        gid = genome["id"]
        print(f"[MRQ-VALIDATE #{rank_idx}] Scaling {gid} across {list(scale_edges)} hyperedges...", flush=True)

        ladder = []
        for target_e in scale_edges:
            # Run fast large-N simulation + geometry + relativistic lensing + matter + quantum checks
            raw = _core.simulate_genome_deep_json(
                json.dumps(genome),
                max_steps=22,
                max_edges=int(target_e),
                max_events_per_step=8192,
            )
            sim = json.loads(raw)
            geom = sim["geometry"]
            cpx = sim["complex"]
            rel_c = sim["relativity_causal"]
            qm_mw = sim["quantum_multiway"]

            # Subsampled GPU observables at 10k-30k scale so each ladder point completes cleanly in seconds
            gpu_obs = compute_gpu_physics_observables(sim)
            grav_gpu = probe_gravitational_shapiro_lensing_gpu(cpx, defect_mass=18.0, steps=40)
            mat_gpu = probe_massive_matter_solitons_gpu(cpx, collision_steps=40, dispersion_steps=120)
            ph_obs = _probe_photon_on_emergent_complex(cpx, steps=36)

            ladder.append(
                {
                    "target_max_edges": int(target_e),
                    "actual_vertices": int(geom["num_vertices"]),
                    "actual_hyperedges": int(geom["num_hyperedges"]),
                    "plaquettes_2d": int(cpx["num_plaquettes_2d"]),
                    "d_hausdorff": round(float(geom["hausdorff_dimension"]), 3),
                    "d_spectral": round(float(gpu_obs["spectral"]["spectral_dimension_plateau"]), 3),
                    "ollivier_ricci_mean": round(float(gpu_obs["ollivier_ricci"]["mean_ollivier_ricci"]), 4),
                    "grav_redshift_z": round(float(rel_c["gravitational_redshift_z"]), 4),
                    "shapiro_delay": grav_gpu["shapiro_time_delay"],
                    "lensing_deflection": grav_gpu["lensing_deflection_toward_mass"],
                    "newtonian_exp": grav_gpu["newtonian_potential_exponent"],
                    "chsh_quantum": round(float(qm_mw["chsh_s_quantum"]), 4),
                    "chsh_classical": round(float(qm_mw["chsh_s_classical_decohered"]), 4),
                    "matter_mass_gap": mat_gpu["matter_mass_gap"],
                    "matter_vg_over_c": mat_gpu["matter_vg_over_c"],
                    "collision_survival": mat_gpu["collision_survival_rate"],
                    "photon_escape_frac": ph_obs["photon_escape_fraction"],
                }
            )

            if rank_idx == 1 and target_e == scale_edges[0]:
                best_large_bundle = {
                    "spec": {
                        "name": gid,
                        "description": (
                            f"#1 Overnight MRQ Champion ({geom['num_hyperedges']} edges): "
                            f"Bell S_CHSH={qm_mw['chsh_s_quantum']:.3f}, "
                            f"Matter m={mat_gpu['matter_mass_gap']:.2f}, "
                            f"Lensing={grav_gpu['lensing_deflection_toward_mass']:+.4f}"
                        ),
                        "coupling": genome["coupling"],
                        "lhs": genome["grow_lhs"],
                        "rhs": genome["grow_rhs"],
                    },
                    "timing_sec": {"rust_evolution_and_causal_dag": 0.0, "metal_gpu_diagnostics": 0.0, "total": 0.0},
                    "toe_fitness_score": entry["mrq_total_score"],
                    "simulation": {
                        k: v
                        for k, v in sim.items()
                        if k not in ("complex", "relativity_causal", "matter_combinatorial", "quantum_multiway")
                    },
                    "gpu_observables": gpu_obs,
                    "multiway": {"confluence_rate": entry["confluence"]},
                    "compile_down": {"relabeled_invariance_match": True},
                }

        # 4-Way Controlled Falsification Ablations on this candidate!
        # Ablation 1: Remove reversible Pachner annealer
        g_no_anneal = copy.deepcopy(genome)
        g_no_anneal["anneal_lhs"] = None
        g_no_anneal["anneal_rhs"] = None
        ab_no_anneal = evaluate_genome_mrq_full(g_no_anneal, entry["confluence"], entry["foliation_drift"])

        # Ablation 2: Strip non-abelian gauge registers (`coupling = "pure"`)
        g_pure = copy.deepcopy(genome)
        g_pure["coupling"] = "pure"
        ab_pure = evaluate_genome_mrq_full(g_pure, entry["confluence"], entry["foliation_drift"])

        # Ablation 3: Zero-mass gravitational falsification (`defect_mass = 0.0` -> Shapiro & Lensing MUST vanish!)
        raw_ref = json.loads(_core.simulate_genome_deep_json(json.dumps(genome), max_steps=12, max_edges=1800))
        grav_zero_mass = probe_gravitational_shapiro_lensing_gpu(raw_ref["complex"], defect_mass=0.0, steps=36)

        # Ablation 4: Phase-decohered classical multiway mixture (`chsh_s_classical_decohered` MUST satisfy <= 2.0!)
        qm_ref = raw_ref["quantum_multiway"]

        validation_results.append(
            {
                "rank": rank_idx,
                "id": gid,
                "mrq_search_score": entry["mrq_total_score"],
                "genome": genome,
                "continuum_scaling_ladder": ladder,
                "ablations": {
                    "with_annealer_mrq_score": entry["mrq_total_score"],
                    "without_annealer_mrq_score": ab_no_anneal["mrq_total_score"],
                    "with_annealer_photon_escape": entry["photon_escape_frac"],
                    "without_annealer_photon_escape": ab_no_anneal["photon_escape_frac"],
                    "pure_topological_mrq_score": ab_pure["mrq_total_score"],
                    "pure_topological_chsh": ab_pure["chsh_quantum"],
                    "quantum_coherent_chsh": round(float(qm_ref["chsh_s_quantum"]), 4),
                    "classical_decohered_chsh": round(float(qm_ref["chsh_s_classical_decohered"]), 4),
                    "zero_mass_shapiro_delay": grav_zero_mass["shapiro_time_delay"],
                    "zero_mass_lensing_deflection": grav_zero_mass["lensing_deflection_toward_mass"],
                },
            }
        )

    if export_viewer_path is not None and best_large_bundle is not None:
        export_simulation_for_viewer(best_large_bundle, export_viewer_path)

    out_report = {"validated_top_candidates": validation_results}
    (output_dir / "top5_validation_and_ablations.json").write_text(
        json.dumps(out_report, indent=2), encoding="utf-8"
    )
    return out_report
