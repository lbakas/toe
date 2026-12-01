"""Command-line interface for the TOE Hypergraph Cosmology, Gravity, and Standard Model Engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from toe import _core
from toe.catalog import RULE_CATALOG, get_rule_spec
from toe.evolutionary_search import run_autonomous_evolution
from toe.electroweak_photon_lab import (
    export_ew_photon_viewer_bundle,
    run_electroweak_higgs_lab,
    run_uv_to_ir_photon_spectroscopy,
)
from toe.export_viewer import export_simulation_for_viewer
from toe.gpu_diagnostics import compute_gpu_physics_observables, metal_available
from toe.overnight_mrq import run_mrq_evolution_wave, validate_and_ablate_top_candidates
from toe.photon_lab import (
    export_photon_viewer_bundle,
    run_photon_rule_search,
    run_photon_verification,
)
from toe.pipeline import run_four_stage_funnel, simulate_and_diagnose
from toe.real_universe_search import run_real_universe_search
from toe.sm_quant_confinement import run_sm_10gate_search
from toe.frontier_13gate import run_frontier_13gate_search
from toe.real_rule_adjudicator import run_real_rule_identification_tournament
from toe.forward_predictions import save_forward_predictions_report
from toe.smooth_manifold_search import run_smooth_space_discovery


def cmd_list(_args: argparse.Namespace) -> None:
    print(f"Metal GPU (`mlx`) Active: {metal_available()}\n")
    print("Available Universe Rules:")
    for name, sp in RULE_CATALOG.items():
        print(f"  - {name:<24} [{sp.coupling:<9}] {sp.description}")


def cmd_simulate(args: argparse.Namespace) -> None:
    spec = get_rule_spec(args.rule)
    res = simulate_and_diagnose(
        spec,
        max_steps=args.steps,
        max_edges=args.max_edges,
        include_multiway=not args.no_multiway,
        include_compile_down=(spec.coupling != "pure"),
    )

    g = res["simulation"]["geometry"]
    gpu = res["gpu_observables"]
    mw = res["multiway"]
    cd = res["compile_down"]

    print(f"=== Universe Simulation: {spec.name} ({spec.coupling}) ===")
    print(f"Backend: {gpu['gpu_backend']} | WL Canonical Hash: {res['simulation']['wl_hash_hex']}")
    print(
        f"Timing : Rust={res['timing_sec']['rust_evolution_and_causal_dag']}s | "
        f"GPU={res['timing_sec']['metal_gpu_diagnostics']}s | Total={res['timing_sec']['total']}s"
    )
    print(f"\n[1] Big Bang & Emergent Spacetime")
    print(
        f"    Active Vertices: {g['num_vertices']} | Hyperedges: {g['num_hyperedges']} | "
        f"Causal Events: {res['simulation']['num_causal_events']}"
    )
    print(
        f"    Hausdorff d_H  : {g['hausdorff_dimension']:.3f} (UV={g['uv_dimension']:.3f}, IR={g['ir_dimension']:.3f})"
    )
    print(
        f"    Spectral  d_S  : {gpu['spectral']['spectral_dimension_plateau']:.3f} "
        f"(UV={gpu['spectral']['spectral_dimension_uv']:.3f} -> IR={gpu['spectral']['spectral_dimension_ir']:.3f})"
    )
    print(
        f"    Horizon Overlap: {g['horizon_overlap_fraction']:.3f} | "
        f"Early H={g['early_expansion_rate']:.3f} | Late t^alpha={g['late_power_law_exponent']:.3f}"
    )

    print(f"\n[2] General Relativity & Causal Invariance")
    if mw:
        print(
            f"    Multiway Confluence : {mw['confluence_rate']:.3f} "
            f"({mw['total_unique_states']} deduplicated WL states, {mw['branchial_edges']} branchial edges)"
        )
    print(
        f"    Ollivier-Ricci (GPU): mean={gpu['ollivier_ricci']['mean_ollivier_ricci']:+.4f} "
        f"± {gpu['ollivier_ricci']['std_ollivier_ricci']:.4f}"
    )
    print(
        f"    Forman-Ricci  (Rust): mean={g['mean_forman_ricci']:+.4f} | "
        f"4D Benincasa-Dowker Action/N: {g['benincasa_dowker_density']:+.4f}"
    )

    print(f"\n[3] Standard Model Gauge & Chirality")
    sm = gpu["standard_model"]
    print(
        f"    Wilson Plaquettes   : U(1)={sm['wilson_u1_plaquette']:+.4f}, "
        f"SU(2)_L={sm['wilson_su2_plaquette']:+.4f}, SU(3)_C={sm['wilson_su3_plaquette']:+.4f}"
    )
    print(
        f"    Yang-Mills Action   : {sm['yang_mills_action_density']:.4f} | "
        f"Chiral SU(2)_L L-R Asymmetry: {sm['chiral_su2_asymmetry']:+.4f}"
    )
    print(
        f"    Topological Defects : {g['defect_count']} | "
        f"WL Symmetry Orbit Ratio: {g['symmetry_orbit_ratio']:.3f} | "
        f"Cone Chirality: {g['chiral_cone_asymmetry']:+.4f}"
    )
    if cd:
        print(
            f"    Compile-Down Check  : Pure Edges={cd['compiled_pure_edges']} | "
            f"Relabeled Topological Recovery={cd['relabeled_invariance_match']}"
        )
    print(f"\n>>> Composite TOE Fitness Score: {res['toe_fitness_score']:.4f}")

    if args.export_viewer:
        out_path = Path(args.export_viewer).resolve()
        export_simulation_for_viewer(res, out_path)
        print(f"Exported 3D viewer bundle to: {out_path}")


def cmd_sweep(args: argparse.Namespace) -> None:
    report = run_four_stage_funnel(procedural_count=args.procedural, coupling=args.coupling)
    print(
        f"=== 4-Stage Funnel Search Completed in {report['elapsed_sec']}s ===\n"
        f"Total Candidates : {report['total_candidates']}\n"
        f"Passed Stage 0   : {report['stage0_passed']} (Non-halting, connected, non-expander)\n"
        f"Passed Stage 1   : {report['stage1_passed']} (Multiway causal invariance & foliation stability)\n"
        f"Stage 3 Evaluated: {report['stage3_evaluated']} (Full GPU Ollivier-Ricci + SM Wilson + BD Action)\n"
    )
    if not report["leaderboard"].is_empty():
        print(report["leaderboard"])


def cmd_compile_down(args: argparse.Namespace) -> None:
    spec = get_rule_spec(args.rule)
    res = json.loads(
        _core.verify_compile_down_json(
            spec.name,
            spec.lhs,
            spec.rhs,
            spec.seed_edges,
            coupling=spec.coupling,
            steps=args.steps,
        )
    )
    print(json.dumps(res, indent=2))


def cmd_photon_sim(args: argparse.Namespace) -> None:
    spec = get_rule_spec(args.rule) if args.mode == "rewrite_rule" else None
    res = run_photon_verification(
        mode=args.mode,
        box_l=args.box_l,
        periodic=args.periodic,
        spec=spec,
        wavepacket_steps=args.steps,
    )
    bg = res["background"]
    pol = res["polarization"]
    wf = res["wavefront"]
    disp = res["dispersion"]
    gl = res["gauss_law"]
    qi = res["quantum_interference"]

    print(f"=== Single-Photon Verification: {res['name']} ({res['gpu_backend']}) ===")
    print(f"Verdict : {res['verdict']} | Photon Score: {res['photon_score']:.4f} ({res['elapsed_sec']}s)")
    print(
        f"Vacuum  : V={bg['vertices']} | 1-Edges={bg['edges_1d']} | "
        f"2-Plaquettes={bg['plaquettes_2d']} | d_H={bg['hausdorff_dimension']:.3f}"
    )
    print(
        f"[1] Topological Gauss Law : max|div E|/|E| = {gl['max_divergence_residual']:.2e} "
        f"(Longitudinal Mode Zero = {gl['longitudinal_leakage_zero']})"
    )
    print(
        f"[2] Helicity & Polariz.   : Transverse Modes = {pol['transverse_modes']} | "
        f"c(+) = {pol['c_helicity_plus']:.4f}, c(-) = {pol['c_helicity_minus']:.4f} "
        f"(Asymmetry = {pol['helicity_speed_asymmetry']:.5f})"
    )
    print(
        f"[3] Light-Cone Wavefront  : Ballistic R^2 = {wf['ballistic_r2']:.4f} | "
        f"Trapped Core Fraction = {wf['trapped_core_fraction']:.4f}"
    )
    print(
        f"[4] Dispersion omega(k)   : c = {disp['speed_of_light_c']:.4f} | "
        f"Linear R^2 = {disp['linear_r2']:.4f} | Photon Mass Gap m_gamma = {disp['effective_photon_mass']:.4f}"
    )
    print(f"    k     = {disp['k_values']}")
    print(f"    omega = {disp['omega_peaks']}")
    print(f"[5] Multiway Interference : Mach-Zehnder Visibility = {qi['mach_zehnder_visibility']:.4f}")

    if res.get("discrete_pump_probe"):
        pp = res["discrete_pump_probe"]
        print(
            f"[6] Discrete Pump-Probe   : Causal Front Speed = {pp['causal_cone_speed']:.3f} hops/step | "
            f"Radii = {pp['wavefront_radii']}"
        )

    if args.export_viewer:
        out_path = Path(args.export_viewer).resolve()
        export_photon_viewer_bundle(res, out_path)
        print(f"Exported animated 3D photon wavepacket bundle to: {out_path}")


def cmd_photon_search(args: argparse.Namespace) -> None:
    df = run_photon_rule_search(box_l_3d=args.box_l_3d, box_l_2d=args.box_l_2d)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(160)
    print("=== Single-Photon Candidate Vacuum Screening ===")
    print(df)


def cmd_evolve(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir).resolve()
    viewer_path = Path(args.export_viewer).resolve() if args.export_viewer else None
    summary = run_autonomous_evolution(
        duration_sec=args.duration_sec,
        batch_size=args.batch_size,
        top_k_deep_per_gen=args.top_k_deep,
        output_dir=out_dir,
        export_viewer_path=viewer_path,
        rng_seed=args.seed,
    )
    print(
        f"\n=== Evolutionary ToE Search Complete ({summary['elapsed_sec']}s / {summary['generations']} gens) ===\n"
        f"Unique Rules Screened : {summary['unique_screened']:,} (Total Generated: {summary['total_generated']:,})\n"
        f"Stage 0 Survivors     : {summary['stage0_passed']:,}\n"
        f"Stage 1 Survivors     : {summary['stage1_passed']:,}\n"
        f"Stage 3 Metal GPU Deep: {summary['deep_gpu_evaluated']:,}\n"
        f"Baseline Best Score   : {summary['baseline_best_score']:.4f}\n"
        f"Discovered Best Score : {summary['champion']['grand_toe_score']:.4f} ({summary['champion']['id']})\n"
    )
    flat_rows = [{k: v for k, v in r.items() if k != "genome"} for r in summary["hall_of_fame"][:15]]
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(165)
    print(pl.DataFrame(flat_rows))


def cmd_mrq_wave(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir).resolve()
    viewer_path = Path(args.export_viewer).resolve() if args.export_viewer else None
    policy = json.loads(args.policy_json) if args.policy_json else None
    summary = run_mrq_evolution_wave(
        wave_index=args.wave,
        duration_sec=args.duration_sec,
        batch_size=args.batch_size,
        top_k_deep=args.top_k_deep,
        max_edges_deep=args.max_edges_deep,
        output_dir=out_dir,
        export_viewer_path=viewer_path,
        initial_policy=policy,
        rng_seed=args.seed,
    )
    print(json.dumps(summary, indent=2), flush=True)


def cmd_mrq_validate(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir).resolve()
    viewer_path = Path(args.export_viewer).resolve() if args.export_viewer else None
    scales = [int(x) for x in args.scales.split(",")]
    res = validate_and_ablate_top_candidates(
        output_dir=out_dir,
        top_k=args.top_k,
        scale_edges=scales,
        export_viewer_path=viewer_path,
    )
    print(f"Validated {len(res['validated_top_candidates'])} candidates across {scales} hyperedges.", flush=True)


def cmd_ew_photon_lab(args: argparse.Namespace) -> None:
    if args.genome_file:
        gdata = json.loads(Path(args.genome_file).read_text(encoding="utf-8"))
        genome = gdata["winner"]["genome"] if "winner" in gdata else gdata
    else:
        # Default to the multi-pass annealed 3+1D manifold `g8363_flip_230_321_p6_c0`!
        mp_path = Path("runs/overnight_mrq/g8363_multipass_anneal_results.json")
        if mp_path.exists():
            genome = json.loads(mp_path.read_text(encoding="utf-8"))["winner"]["genome"]
        else:
            sp = get_rule_spec("big_bang_sm_3d")
            genome = {
                "id": sp.name,
                "generation": 0,
                "lineage": "catalog",
                "arity": 3,
                "seed_edges": sp.seed_edges,
                "grow_lhs": sp.lhs,
                "grow_rhs": sp.rhs,
                "anneal_lhs": None,
                "anneal_rhs": None,
                "anneal_every": 1,
                "anneal_passes": 1,
                "post_cool_sweeps": 0,
                "coupling": sp.coupling,
            }

    sim = json.loads(
        _core.simulate_genome_deep_json(
            json.dumps(genome),
            max_steps=20,
            max_edges=args.max_edges,
            max_events_per_step=8192,
        )
    )
    sim["gpu_observables"] = compute_gpu_physics_observables(sim)

    uv_ir = run_uv_to_ir_photon_spectroscopy(sim["complex"], steps=200)
    ew = run_electroweak_higgs_lab(sim, vev_target=args.vev, steps_disp=340)

    print(f"=== [1] UV-to-IR Photon Homogenization & Dispersion on {genome['id']} (E={sim['geometry']['num_hyperedges']}) ===")
    print(
        f"Extrapolated c_IR = {uv_ir['c_ir_extrapolated']:.4f} | "
        f"IR Light-Cone R^2 = {uv_ir['ir_light_cone_r2']:.4f} | "
        f"Planck Dispersion xi_QG = {uv_ir['planck_dispersion_xi_qg']:+.4f}"
    )
    print(
        f"UV -> IR Ballistic Transparency: {uv_ir['uv_transparency_pct']:.1f}% (Planck UV) -> "
        f"{uv_ir['ir_transparency_pct']:.1f}% (Optical/CMB IR)"
    )
    print(pl.DataFrame(uv_ir["wavelength_ladder"]))

    ec = ew["emergent_couplings"]
    bm = ew["broken_phase_masses"]
    hm = ew["hot_symmetric_masses"]["bosons_all_massless"]
    print(f"\n=== [2] Electroweak Higgs Symmetry Breaking SU(2)_L x U(1)_Y -> gamma + W^+/- + Z^0 ===")
    print(f"Verified = {ew['symmetry_breaking_verified']} | Higgs VEV = {ew['higgs_condensate']['measured_vev']:.4f} (Uniformity = {ew['higgs_condensate']['vev_uniformity']:.5f})")
    print(
        f"Emergent Couplings: g = {ec['g_su2']:.4f}, g' = {ec['gp_u1']:.4f} | "
        f"sin^2(theta_W): Predicted = {ec['weinberg_sin2_theta_predicted']:.4f}, "
        f"Measured (1 - m_W^2/m_Z^2) = {ec['weinberg_sin2_theta_measured']:.4f} "
        f"(m_W/m_Z = {ec['mw_over_mz_measured']:.4f})"
    )
    print(f"Hot Big Bang Phase (T > T_EW, <Phi>=0) Masses : {hm}")
    print(
        f"Broken Higgs Phase (T < T_EW, <Phi>=v) Masses : "
        f"m_gamma = {bm['m_photon_gamma']:.4f}, m_W- = {bm['m_w_minus']:.4f}, "
        f"m_W+ = {bm['m_w_plus']:.4f}, m_Z0 = {bm['m_z_zero']:.4f} "
        f"(Analytic m_W={bm['m_w_analytic']:.4f}, m_Z={bm['m_z_analytic']:.4f})"
    )

    if args.output_json:
        out_j = Path(args.output_json).resolve()
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(
            json.dumps(
                {
                    "genome_id": genome["id"],
                    "vertices": len(sim["vertices"]),
                    "hyperedges": sim["geometry"]["num_hyperedges"],
                    "spectral_dim": sim["gpu_observables"]["spectral"]["spectral_dimension_plateau"],
                    "uv_ir_photon": uv_ir,
                    "electroweak": {k: v for k, v in ew.items() if not k.startswith("_")},
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if args.export_viewer:
        vp = Path(args.export_viewer).resolve()
        export_ew_photon_viewer_bundle(genome["id"], uv_ir, ew, vp)
        print(f"Exported 3D Electroweak + IR-Photon bundle to: {vp}")


def cmd_real_search(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir).resolve()
    viewer_path = Path(args.export_viewer).resolve() if args.export_viewer else None
    summary = run_real_universe_search(
        duration_sec=args.duration_sec,
        batch_size=args.batch_size,
        top_k_deep=args.top_k_deep,
        max_edges_deep=args.max_edges_deep,
        continuum_edges=args.continuum_edges,
        output_dir=out_dir,
        export_viewer_path=viewer_path,
        rng_seed=args.seed,
    )
    champ = summary["champion"]
    print(
        f"\n=== 7-Gate Real-Universe Search Complete ({summary['elapsed_sec']}s / {summary['generations']} gens) ===\n"
        f"Unique Genomes Screened : {summary['unique_screened']:,} (Total Generated: {summary['total_generated']:,})\n"
        f"Stage 0 Local Survivors : {summary['stage0_passed']:,}\n"
        f"Stage 1 Causal Survivors: {summary['stage1_passed']:,}\n"
        f"Stage 3 7-Gate Deep GPU : {summary['deep_evaluated']:,}\n"
        f"7/7 Gate Universes Found: {summary['seven_gate_universes_found']}\n"
    )
    if champ:
        print(
            f"Champion Rule           : {champ['id']} ({champ['gates_passed_count']}/7 Gates | "
            f"Score={champ['real_universe_score']:.4f} | max_deg={champ['max_degree']}, R_max={champ['max_geodesic_radius']})"
        )


def cmd_sm_search(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir).resolve()
    viewer_path = Path(args.export_viewer).resolve() if args.export_viewer else None
    scales = [int(x.strip()) for x in args.scales.split(",") if x.strip()]
    summary = run_sm_10gate_search(
        duration_sec=args.duration_sec,
        batch_size=args.batch_size,
        top_k_deep=args.top_k_deep,
        max_edges_deep=args.max_edges_deep,
        continuum_scales=scales,
        output_dir=out_dir,
        export_viewer_path=viewer_path,
        rng_seed=args.seed,
    )
    champ = summary["champion"]
    print(
        f"\n=== 10-Gate Quantitative SM + Gravity Search Complete ({summary['elapsed_sec']}s / {summary['generations']} gens) ===\n"
        f"Unique Genomes Screened : {summary['unique_screened']:,} (Total Generated: {summary['total_generated']:,})\n"
        f"Stage 0 Local Survivors : {summary['stage0_passed']:,}\n"
        f"Stage 1 Causal Survivors: {summary['stage1_passed']:,}\n"
        f"Stage 3 10-Gate Deep GPU: {summary['deep_evaluated']:,}\n"
        f"10/10 Universes Found   : {summary['ten_gate_universes_found']}\n"
        f"Champion Rule           : {champ['id']} ({champ['gates_passed_count']}/10 Gates | Score={champ['sm10_fitness_score']:.4f} | "
        f"max_deg={champ['max_degree']}, sin2_MZ={champ['sin2_theta_w_mz']:.4f}, alpha^-1={champ['alpha_em_inv_thomson']:.1f}, "
        f"m3/m1={champ['gen3_over_gen1_ratio']:.1f}x, sigma_QCD={champ['sigma_qcd']:.3f}, M_p={champ['baryon_proton_mass']:.3f})"
    )


def cmd_frontier_search(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir).resolve()
    viewer_path = Path(args.export_viewer).resolve() if args.export_viewer else None
    summary = run_frontier_13gate_search(
        duration_sec=args.duration_sec,
        batch_size=args.batch_size,
        top_k_deep=args.top_k_deep,
        max_edges_deep=args.max_edges_deep,
        ultra_edges=args.ultra_edges,
        output_dir=out_dir,
        export_viewer_path=viewer_path,
        rng_seed=args.seed,
    )
    champ = summary["champion"]
    u100 = summary["ultra_100k_continuum"]
    print(
        f"\n=== 13-Gate Frontier Discovery + 100k+ Continuum Audit Complete ({summary['elapsed_sec']}s / {summary['generations']} gens) ===\n"
        f"Unique Genomes Screened : {summary['unique_screened']:,} (Total Generated: {summary['total_generated']:,})\n"
        f"Stage 0 Local Survivors : {summary['stage0_passed']:,}\n"
        f"Stage 1 Causal Survivors: {summary['stage1_passed']:,}\n"
        f"Stage 3 13-Gate Deep GPU: {summary['deep_evaluated']:,}\n"
        f"13/13 Universes Found   : {summary['thirteen_gate_universes_found']}\n"
        f"Champion Rule           : {champ['id']} ({champ['gates_passed_count']}/13 Gates | Score={champ['frontier13_score']:.4f} | "
        f"sin2_MZ={champ['sin2_theta_w_mz']:.4f}, alpha^-1={champ['alpha_em_inv_thomson']:.1f}, |V_us|={champ['cabibbo_vus']:.4f}, "
        f"dc_boost={champ['rel_c_boost_drift']:.4f}, Lambda_cancel={champ['uv_lambda_cancel_pct']:.4f}%)\n"
        f"Ultra-Continuum Audit   : E={u100['hyperedges']:,} (V={u100['vertices']:,}) | max_deg={u100['max_degree']} "
        f"({u100['max_deg_fraction_of_v']*100:.4f}% of V) | M_p={u100['baryon_proton_mass']:.4f} | rho_Lambda={u100['rho_lambda_ir_100k']:.6f}"
    )


def cmd_identify_real_rule(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir).resolve()
    viewer_path = Path(args.export_viewer).resolve() if args.export_viewer else None
    summary = run_real_rule_identification_tournament(
        duration_sec=args.duration_sec,
        batch_size=args.batch_size,
        ultra_edges=args.ultra_edges,
        output_dir=out_dir,
        export_viewer_path=viewer_path,
        rng_seed=args.seed,
    )
    win = summary["undisputed_winner"]
    u270 = summary["winner_ultra_continuum"]
    print(
        f"\n=== 18-Gate Real-Rule Uniqueness Tournament Complete ({summary['elapsed_sec']}s / {summary['generations']} gens) ===\n"
        f"Unique Genomes Screened : {summary['unique_screened']:,} | 18-Gate Deep Audits: {summary['deep_18gate_evaluated']}\n"
        f"18/18 Real Rules Found  : {summary['eighteen_gate_universes_found']}\n"
        f"Undisputed #1 Winner    : {win['id']} ({win['gates_passed_count']}/18 Gates | chi^2/dof={win['chi2_reduced_12obs']:.4f} | "
        f"Score={win['adjudicator_score']:.4f})\n"
        f"  2-Loop SM Constants   : sin^2(theta_W)={win['sin2_theta_w_2loop']:.5f} (PDG 0.23122) | "
        f"alpha_EM^-1={win['alpha_em_inv_2loop']:.3f} (PDG 137.036) | m_b/m_tau={win['mb_over_mtau_mz']:.4f} (PDG 1.621)\n"
        f"  Flavor & Baryons      : |V_us|={win['cabibbo_vus']:.4f} | Mp/Mrho={win['mp_over_mrho_hyperfine']:.4f} (PDG 1.2103) | "
        f"eta_B={win['eta_baryon_asymmetry']:.2e}\n"
        f"  Cosmology & Seed Univ.: n_s={win['cmb_ns']:.4f} (Planck 0.9649), r={win['cmb_tensor_r']:.5f} | "
        f"Seed2 dW_SU2={win['seed2_delta_w_su2']:.4f} | Boost dc/c={win['rel_c_boost_drift']:.4f}\n"
        f"  Ultra-Continuum Audit : E={u270['hyperedges']:,} (V={u270['vertices']:,}) | max_deg={u270['max_degree']}"
    )


def cmd_forward_predictions(args: argparse.Namespace) -> None:
    out_p = Path(args.output_json).resolve()
    preds = save_forward_predictions_report(output_path=out_p)
    print(json.dumps(preds, indent=2), flush=True)


def cmd_smooth_search(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir).resolve()
    viewer_js = Path(args.export_viewer).resolve() if args.export_viewer else None
    rep = run_smooth_space_discovery(
        num_variants_per_family=args.variants,
        top_k_deep=args.top_k_deep,
        output_dir=out_dir,
        export_viewer_js=viewer_js,
        rng_seed=args.seed,
    )
    bs = rep["best_smooth_universe"]
    bg = rep["best_global_s3_universe"]
    be = rep["best_embedded_pocket_universe"]
    c65 = rep["continuum_65k_verification"]
    print(
        f"\n=== 21-Gate Smooth Riemannian 3-Manifold Discovery Complete ({rep['elapsed_sec']}s) ===\n"
        f"Variants Screened       : {rep['total_smooth_variants_screened']} | Deep 21-Gate Audits: {rep['deep_21gate_evaluated']}\n"
        f"Best Smooth Universe    : {bs['id']} ({bs['gates_21_passed_count']}/21 Gates | {bs['smoothness_mode']} | "
        f"S2_int={bs['interior_s2_link_fraction']*100:.1f}% | d_S={bs['d_spectral_ir']:.3f} | chi^2/dof={bs['chi2_reduced_13obs']:.3f})\n"
        f"Best Global S^3 Rule    : {bg['id']} ({bg['gates_21_passed_count']}/21 Gates | S2_glob={bg['global_s2_link_fraction']*100:.1f}%)\n"
        + (
            f"Best Embedded Pocket    : {be['id']} ({be['gates_21_passed_count']}/21 Gates | "
            f"pocket={be['smooth_pocket_vertices']}/{be['vertices']} vertices = {be['smooth_pocket_fraction']*100:.1f}%)\n"
            if be
            else ""
        )
        + f"65k Continuum Audit     : E={c65['hyperedges']:,} (V={c65['vertices']:,}) | max_deg={c65['max_degree']} | "
        f"S2_links={c65['global_s2_link_fraction']*100:.1f}% | d_S={c65['d_spectral_ir']:.3f}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="toe", description="Hypergraph Physics Engine (Rust + Metal MLX)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List curated Big Bang / Gravity / Standard Model rules")

    p_sim = sub.add_parser("simulate", help="Simulate a hypergraph universe and run full diagnostics")
    p_sim.add_argument("--rule", default="big_bang_sm_3d", choices=sorted(RULE_CATALOG))
    p_sim.add_argument("--steps", type=int, default=None)
    p_sim.add_argument("--max-edges", type=int, default=None)
    p_sim.add_argument("--no-multiway", action="store_true")
    p_sim.add_argument(
        "--export-viewer",
        default="viewer/sim_data.js",
        help="Path to write interactive 3D viewer JS data bundle",
    )

    p_sweep = sub.add_parser("sweep", help="Run the 4-stage parallel rule search funnel")
    p_sweep.add_argument("--procedural", type=int, default=18)
    p_sweep.add_argument("--coupling", default="chiral_sm", choices=["pure", "ym", "chiral_sm"])

    p_cd = sub.add_parser("compile-down", help="Verify decorated -> pure unlabeled topological compilation")
    p_cd.add_argument("--rule", default="big_bang_sm_3d", choices=sorted(RULE_CATALOG))
    p_cd.add_argument("--steps", type=int, default=4)

    p_ph = sub.add_parser("photon-sim", help="Simulate a single photon wavepacket & omega(k) dispersion on Metal GPU")
    p_ph.add_argument("--mode", default="string_net_3d", choices=["string_net_3d", "string_net_2d", "rewrite_rule"])
    p_ph.add_argument("--box-l", type=int, default=20, help="Linear box diameter L (L^3 vertices in 3D)")
    p_ph.add_argument("--periodic", action="store_true")
    p_ph.add_argument("--rule", default="big_bang_sm_3d", choices=sorted(RULE_CATALOG))
    p_ph.add_argument("--steps", type=int, default=44)
    p_ph.add_argument("--export-viewer", default="viewer/sim_data.js")

    p_ps = sub.add_parser("photon-search", help="Screen candidate hypergraph vacua for 3+1D single-photon viability")
    p_ps.add_argument("--box-l-3d", type=int, default=20)
    p_ps.add_argument("--box-l-2d", type=int, default=36)

    p_ev = sub.add_parser("evolve", help="Run autonomous multi-core + Metal GPU evolutionary ToE rule discovery")
    p_ev.add_argument("--duration-sec", type=float, default=1620.0)
    p_ev.add_argument("--batch-size", type=int, default=800)
    p_ev.add_argument("--top-k-deep", type=int, default=6)
    p_ev.add_argument("--seed", type=int, default=20261128)
    p_ev.add_argument("--output-dir", default="runs/search_30m")
    p_ev.add_argument("--export-viewer", default="viewer/sim_data.js")

    p_mw = sub.add_parser("mrq-wave", help="Run an adaptive overnight Matter+Quantum+Relativity evolutionary wave")
    p_mw.add_argument("--wave", type=int, default=1)
    p_mw.add_argument("--duration-sec", type=float, default=8400.0)
    p_mw.add_argument("--batch-size", type=int, default=1000)
    p_mw.add_argument("--top-k-deep", type=int, default=4)
    p_mw.add_argument("--max-edges-deep", type=int, default=1600)
    p_mw.add_argument("--seed", type=int, default=20261129)
    p_mw.add_argument("--policy-json", default=None)
    p_mw.add_argument("--output-dir", default="runs/overnight_mrq")
    p_mw.add_argument("--export-viewer", default="viewer/sim_data.js")

    p_mv = sub.add_parser("mrq-validate", help="Run 10k-30k hyperedge validation & ablations on Top-K MRQ rules")
    p_mv.add_argument("--output-dir", default="runs/overnight_mrq")
    p_mv.add_argument("--top-k", type=int, default=5)
    p_mv.add_argument("--scales", default="10000,20000,30000")
    p_mv.add_argument("--export-viewer", default="viewer/sim_data.js")

    p_ew = sub.add_parser(
        "ew-photon-lab",
        help="Run UV-to-IR photon homogenization & SU(2)xU(1)->gamma+W+Z Higgs symmetry breaking on Metal GPU",
    )
    p_ew.add_argument("--genome-file", default=None)
    p_ew.add_argument("--max-edges", type=int, default=14000)
    p_ew.add_argument("--vev", type=float, default=1.20)
    p_ew.add_argument("--output-json", default="runs/overnight_mrq/ew_and_ir_photon_results.json")
    p_ew.add_argument("--export-viewer", default="viewer/sim_data.js")

    p_rs = sub.add_parser(
        "real-search",
        help="Run strict hub-free 7-gate Real-Universe search (Locality + GR + IR Photon + EW + Fermions + Bell)",
    )
    p_rs.add_argument("--duration-sec", type=float, default=1080.0)
    p_rs.add_argument("--batch-size", type=int, default=1200)
    p_rs.add_argument("--top-k-deep", type=int, default=4)
    p_rs.add_argument("--max-edges-deep", type=int, default=2200)
    p_rs.add_argument("--continuum-edges", type=int, default=12000)
    p_rs.add_argument("--seed", type=int, default=20261129)
    p_rs.add_argument("--output-dir", default="runs/real_universe_v2")
    p_rs.add_argument("--export-viewer", default="viewer/sim_data.js")

    p_sm = sub.add_parser(
        "sm-search",
        help="Run 10-gate Quantitative Standard Model + Regge Continuum + SU(3) Confinement discovery search",
    )
    p_sm.add_argument("--duration-sec", type=float, default=600.0)
    p_sm.add_argument("--batch-size", type=int, default=1500)
    p_sm.add_argument("--top-k-deep", type=int, default=4)
    p_sm.add_argument("--max-edges-deep", type=int, default=2800)
    p_sm.add_argument("--scales", default="10000,25000")
    p_sm.add_argument("--seed", type=int, default=20261131)
    p_sm.add_argument("--output-dir", default="runs/sm_10gate_v3")
    p_sm.add_argument("--export-viewer", default="viewer/sim_data.js")

    p_fr = sub.add_parser(
        "frontier-search",
        help="Run 13-gate Frontier Discovery (Lorentz/GRB + CKM/PMNS/Anomalies + Dark Energy Lambda + 100k+ Continuum)",
    )
    p_fr.add_argument("--duration-sec", type=float, default=480.0)
    p_fr.add_argument("--batch-size", type=int, default=1500)
    p_fr.add_argument("--top-k-deep", type=int, default=3)
    p_fr.add_argument("--max-edges-deep", type=int, default=2800)
    p_fr.add_argument("--ultra-edges", type=int, default=110000)
    p_fr.add_argument("--seed", type=int, default=20261201)
    p_fr.add_argument("--output-dir", default="runs/frontier_13gate_v4")
    p_fr.add_argument("--export-viewer", default="viewer/sim_data.js")

    p_ir = sub.add_parser(
        "identify-real-rule",
        help="Run 18-gate Pauli-simple uniqueness + 2-loop PDG/NuFIT/Planck chi^2 tournament to identify the #1 real rule",
    )
    p_ir.add_argument("--duration-sec", type=float, default=360.0)
    p_ir.add_argument("--batch-size", type=int, default=1500)
    p_ir.add_argument("--ultra-edges", type=int, default=110000)
    p_ir.add_argument("--seed", type=int, default=20261205)
    p_ir.add_argument("--output-dir", default="runs/real_rule_tournament_v5")
    p_ir.add_argument("--export-viewer", default="viewer/sim_data.js")

    p_fp = sub.add_parser(
        "forward-predictions",
        help="Compute 2026-2035 forward experimental predictions & falsification bounds for #1 21/21 smooth rule s3_smooth_178633",
    )
    p_fp.add_argument("--output-json", default="runs/smooth_space_v6/s3_smooth_forward_predictions.json")

    p_ss = sub.add_parser(
        "smooth-search",
        help="Discover & audit 21-gate Smooth Riemannian 3-Manifold rules (global S^3 + embedded horizon interior)",
    )
    p_ss.add_argument("--variants", type=int, default=160)
    p_ss.add_argument("--top-k-deep", type=int, default=6)
    p_ss.add_argument("--seed", type=int, default=20261215)
    p_ss.add_argument("--output-dir", default="runs/smooth_space_v6")
    p_ss.add_argument("--export-viewer", default="public/sim_data_smooth.js")

    args = parser.parse_args()
    if args.command == "list":
        cmd_list(args)
    elif args.command == "simulate":
        cmd_simulate(args)
    elif args.command == "sweep":
        cmd_sweep(args)
    elif args.command == "compile-down":
        cmd_compile_down(args)
    elif args.command == "photon-sim":
        cmd_photon_sim(args)
    elif args.command == "photon-search":
        cmd_photon_search(args)
    elif args.command == "evolve":
        cmd_evolve(args)
    elif args.command == "mrq-wave":
        cmd_mrq_wave(args)
    elif args.command == "mrq-validate":
        cmd_mrq_validate(args)
    elif args.command == "ew-photon-lab":
        cmd_ew_photon_lab(args)
    elif args.command == "real-search":
        cmd_real_search(args)
    elif args.command == "sm-search":
        cmd_sm_search(args)
    elif args.command == "frontier-search":
        cmd_frontier_search(args)
    elif args.command == "identify-real-rule":
        cmd_identify_real_rule(args)
    elif args.command == "forward-predictions":
        cmd_forward_predictions(args)
    elif args.command == "smooth-search":
        cmd_smooth_search(args)


if __name__ == "__main__":
    main()
