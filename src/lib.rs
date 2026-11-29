pub mod compiler;
pub mod engine;
pub mod funnel;
pub mod geometry;
pub mod matter;
pub mod model;
pub mod multiway;
pub mod photon;
pub mod quantum;
pub mod relativity;
pub mod search;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::compiler::{
    compile_decorated_to_pure, decompile_pure_to_decorated, scramble_vertex_ids, CompileDownReport,
};
use crate::engine::run_cosmology;
use crate::funnel::{
    generate_procedural_candidates, screen_candidates_parallel, FunnelCandidate,
};
use crate::geometry::{build_spatial_projection, compute_geometry_report};
use crate::matter::analyze_combinatorial_matter;
use crate::model::{GaugeCouplingMode, GaugeRegister, Hypergraph, RewriteRule};
use crate::multiway::{analyze_multiway, canonical_wl_hash};
use crate::photon::{
    build_string_net_vacuum, extract_hypergraph_2complex, run_discrete_pump_probe,
};
use crate::quantum::{analyze_quantum_multiway, compute_multiway_bell_entanglement, C64};
use crate::relativity::analyze_causal_time_dilation;
use crate::search::{
    evolve_genome, evolve_genome_boosted, generate_next_population, screen_genomes_parallel, MutationPolicy, RuleGenome,
};

fn parse_coupling(mode: &str) -> PyResult<GaugeCouplingMode> {
    match mode {
        "pure" | "PureTopological" => Ok(GaugeCouplingMode::PureTopological),
        "ym" | "ConservativeYangMills" => Ok(GaugeCouplingMode::ConservativeYangMills),
        "chiral_sm" | "ChiralElectroweakStrong" => Ok(GaugeCouplingMode::ChiralElectroweakStrong),
        other => Err(PyValueError::new_err(format!(
            "Unknown coupling mode '{other}'. Expected 'pure', 'ym', or 'chiral_sm'."
        ))),
    }
}

/// Run a cosmological Big Bang hypergraph evolution in Rust and return a JSON payload containing:
/// - evolution history, causal DAG links, active hyperedges & spatial 2-section links,
/// - U(1)xSU(2)xSU(3) + chirality link arrays ready for zero-copy MLX Metal GPU tensors,
/// - fast Rust geometry observables (Hausdorff dimension, Augmented Forman-Ricci, 4D Benincasa-Dowker action, horizon overlap).
#[pyfunction]
#[pyo3(signature = (
    rule_name,
    lhs,
    rhs,
    seed_edges,
    coupling = "chiral_sm",
    seed_gauges = None,
    max_steps = 12,
    max_edges = 25000,
    max_events_per_step = 4096,
    reverse_tiebreak = false,
    max_bfs_radius = 10,
    bfs_samples = 48
))]
#[allow(clippy::too_many_arguments)]
fn simulate_universe_json(
    py: Python<'_>,
    rule_name: String,
    lhs: Vec<Vec<u32>>,
    rhs: Vec<Vec<u32>>,
    seed_edges: Vec<Vec<u32>>,
    coupling: &str,
    seed_gauges: Option<Vec<(u8, u8, u8, i8)>>,
    max_steps: u32,
    max_edges: usize,
    max_events_per_step: usize,
    reverse_tiebreak: bool,
    max_bfs_radius: usize,
    bfs_samples: usize,
) -> PyResult<String> {
    let coupling_mode = parse_coupling(coupling)?;
    let decorated = coupling_mode != GaugeCouplingMode::PureTopological;

    let parsed_gauges: Vec<GaugeRegister> = if let Some(gs) = seed_gauges {
        gs.into_iter()
            .map(|(u1, su2, su3, ch)| GaugeRegister::new(u1, su2, su3, ch))
            .collect()
    } else if decorated {
        seed_edges
            .iter()
            .enumerate()
            .map(|(i, _)| {
                GaugeRegister::new(
                    ((i * 3 + 1) % 12) as u8,
                    (2 + (i % 3) * 2) as u8,
                    ((9 * (i % 3) + 3 * ((i + 1) % 3) + 1) % 27) as u8,
                    if i % 2 == 0 { -1 } else { 1 },
                )
            })
            .collect()
    } else {
        vec![GaugeRegister::identity(); seed_edges.len()]
    };

    let json_str = py.allow_threads(|| {
        let rule = RewriteRule::new(rule_name, lhs, rhs, coupling_mode);
        let hg = Hypergraph::from_seed(
            &seed_edges,
            if decorated { Some(&parsed_gauges) } else { None },
            decorated,
        );
        let evo = run_cosmology(
            hg,
            &rule,
            max_steps,
            max_edges,
            max_events_per_step,
            reverse_tiebreak,
        );
        let proj = build_spatial_projection(&evo.final_graph);
        let geom = compute_geometry_report(
            &evo.final_graph,
            &proj,
            &evo.causal_dag,
            &evo.history,
            max_bfs_radius,
            bfs_samples,
        );

        let causal_links: Vec<(u32, u32)> = evo
            .causal_dag
            .events
            .iter()
            .flat_map(|ev| ev.parent_events.iter().map(move |&p| (p, ev.id)))
            .collect();

        let hyperedges_export: Vec<(Vec<u32>, [i16; 4], u32)> = evo
            .final_graph
            .alive_edge_ids
            .iter()
            .map(|&eid| {
                let e = &evo.final_graph.edges[eid as usize];
                (
                    e.nodes.clone(),
                    [
                        e.gauge.u1 as i16,
                        e.gauge.su2 as i16,
                        e.gauge.su3 as i16,
                        e.gauge.chirality as i16,
                    ],
                    e.birth_step,
                )
            })
            .collect();

        let projected_links: Vec<(usize, usize, [i16; 4])> = proj
            .edge_links
            .iter()
            .map(|&(u, v, g)| {
                (
                    u,
                    v,
                    [
                        g.u1 as i16,
                        g.su2 as i16,
                        g.su3 as i16,
                        g.chirality as i16,
                    ],
                )
            })
            .collect();

        let payload = serde_json::json!({
            "rule_name": rule.name,
            "decorated": decorated,
            "wl_hash_hex": format!("{:032x}", canonical_wl_hash(&evo.final_graph, 4)),
            "history": evo.history,
            "geometry": geom,
            "vertices": proj.vertices,
            "projected_links": projected_links,
            "hyperedges": hyperedges_export,
            "causal_links": causal_links,
            "num_causal_events": evo.causal_dag.events.len(),
        });
        serde_json::to_string(&payload).unwrap()
    });

    Ok(json_str)
}

/// Analyze multiway branching, Weisfeiler-Lehman state deduplication, causal invariance confluence,
/// and branchial graph clustering in Rust.
#[pyfunction]
#[pyo3(signature = (
    rule_name,
    lhs,
    rhs,
    seed_edges,
    coupling = "pure",
    max_depth = 5,
    max_states_per_layer = 64,
    max_branches_per_state = 16
))]
#[allow(clippy::too_many_arguments)]
fn analyze_multiway_json(
    py: Python<'_>,
    rule_name: String,
    lhs: Vec<Vec<u32>>,
    rhs: Vec<Vec<u32>>,
    seed_edges: Vec<Vec<u32>>,
    coupling: &str,
    max_depth: u32,
    max_states_per_layer: usize,
    max_branches_per_state: usize,
) -> PyResult<String> {
    let coupling_mode = parse_coupling(coupling)?;
    let decorated = coupling_mode != GaugeCouplingMode::PureTopological;

    let out = py.allow_threads(|| {
        let rule = RewriteRule::new(rule_name, lhs, rhs, coupling_mode);
        let seed_gauges: Vec<GaugeRegister> = seed_edges
            .iter()
            .enumerate()
            .map(|(i, _)| {
                if decorated {
                    GaugeRegister::new((i % 12) as u8, (2 + (i % 3) * 2) as u8, (i % 27) as u8, -1)
                } else {
                    GaugeRegister::identity()
                }
            })
            .collect();
        let seed = Hypergraph::from_seed(
            &seed_edges,
            if decorated { Some(&seed_gauges) } else { None },
            decorated,
        );
        let summary = analyze_multiway(
            &seed,
            &rule,
            max_depth,
            max_states_per_layer,
            max_branches_per_state,
        );
        serde_json::to_string(&summary).unwrap()
    });
    Ok(out)
}

/// Verify the Compile-Down Gadget Compiler: evolve a gauge-decorated universe, compile all U(1)xSU(2)xSU(3)+chiral
/// registers into a 100% pure unlabeled hypergraph, scramble all vertex IDs, and decompile back to verify
/// lossless topological recovery of gauge charges.
#[pyfunction]
#[pyo3(signature = (rule_name, lhs, rhs, seed_edges, coupling = "chiral_sm", steps = 5))]
fn verify_compile_down_json(
    py: Python<'_>,
    rule_name: String,
    lhs: Vec<Vec<u32>>,
    rhs: Vec<Vec<u32>>,
    seed_edges: Vec<Vec<u32>>,
    coupling: &str,
    steps: u32,
) -> PyResult<String> {
    let coupling_mode = parse_coupling(coupling)?;
    let out = py.allow_threads(|| {
        let rule = RewriteRule::new(rule_name, lhs, rhs, coupling_mode);
        let seed_gauges: Vec<GaugeRegister> = seed_edges
            .iter()
            .enumerate()
            .map(|(i, _)| {
                GaugeRegister::new(
                    ((i * 5 + 2) % 12) as u8,
                    (2 + (i % 3) * 2) as u8,
                    ((9 * (i % 3) + 3 * ((i + 2) % 3) + 2) % 27) as u8,
                    if i % 2 == 0 { -1 } else { 1 },
                )
            })
            .collect();
        let hg = Hypergraph::from_seed(&seed_edges, Some(&seed_gauges), true);
        let evo = run_cosmology(hg, &rule, steps, 4000, 1024, false);
        let orig = &evo.final_graph;
        let orig_hash = canonical_wl_hash(orig, 4);

        let pure = compile_decorated_to_pure(orig);
        let rec_direct = decompile_pure_to_decorated(&pure);
        let direct_hash = canonical_wl_hash(&rec_direct, 4);

        let pure_scrambled = scramble_vertex_ids(&pure);
        let rec_scrambled = decompile_pure_to_decorated(&pure_scrambled);
        let scrambled_hash = canonical_wl_hash(&rec_scrambled, 4);

        let report = CompileDownReport {
            original_vertices: orig.num_active_vertices(),
            original_edges: orig.num_alive_edges(),
            compiled_pure_vertices: pure.num_active_vertices(),
            compiled_pure_edges: pure.num_alive_edges(),
            exact_roundtrip_match: orig_hash == direct_hash,
            relabeled_invariance_match: orig_hash == scrambled_hash && !pure_scrambled.decorated,
        };
        serde_json::to_string(&report).unwrap()
    });
    Ok(out)
}

/// Run Rayon multi-core Stage 0 + Stage 1 screening over a JSON list of candidate rules (or procedural rules).
#[pyfunction]
#[pyo3(signature = (candidates_json = None, procedural_count = 24, coupling = "chiral_sm", stage0_steps = 8, stage0_max_edges = 600, min_confluence = 0.5))]
fn screen_rules_parallel_json(
    py: Python<'_>,
    candidates_json: Option<String>,
    procedural_count: usize,
    coupling: &str,
    stage0_steps: u32,
    stage0_max_edges: usize,
    min_confluence: f64,
) -> PyResult<String> {
    let coupling_mode = parse_coupling(coupling)?;
    let candidates: Vec<FunnelCandidate> = if let Some(js) = candidates_json {
        serde_json::from_str(&js)
            .map_err(|e| PyValueError::new_err(format!("Invalid candidates_json: {e}")))?
    } else {
        generate_procedural_candidates(procedural_count, coupling_mode)
    };

    let out = py.allow_threads(|| {
        let res = screen_candidates_parallel(&candidates, stage0_steps, stage0_max_edges, min_confluence);
        serde_json::to_string(&res).unwrap()
    });
    Ok(out)
}

/// Build a 2-complex `(V, E_1, F_2)` for single-photon string-net propagation & dispersion testing:
/// Either from a closed-loop string-net condensate (`mode = "string_net_3d"` or `"string_net_2d"`)
/// OR by evolving an arbitrary rewrite rule (`lhs`, `rhs`, `seed_edges`) and extracting its emergent 2-complex!
#[pyfunction]
#[pyo3(signature = (
    mode = "string_net_3d",
    box_l = 18,
    periodic = false,
    rule_name = None,
    lhs = None,
    rhs = None,
    seed_edges = None,
    max_steps = 11,
    max_edges = 5000,
    probe_steps = 5
))]
#[allow(clippy::too_many_arguments)]
fn prepare_photon_background_json(
    py: Python<'_>,
    mode: &str,
    box_l: usize,
    periodic: bool,
    rule_name: Option<String>,
    lhs: Option<Vec<Vec<u32>>>,
    rhs: Option<Vec<Vec<u32>>>,
    seed_edges: Option<Vec<Vec<u32>>>,
    max_steps: u32,
    max_edges: usize,
    probe_steps: usize,
) -> PyResult<String> {
    let out = py.allow_threads(|| -> Result<String, String> {
        let (hg, coords_opt, pump_probe) = match mode {
            "string_net_3d" => {
                let (h, c) = build_string_net_vacuum(box_l, 3, periodic);
                (h, Some(c), None)
            }
            "string_net_2d" => {
                let (h, c) = build_string_net_vacuum(box_l, 2, periodic);
                (h, Some(c), None)
            }
            "rewrite_rule" => {
                let rname = rule_name.unwrap_or_else(|| "custom_rule".to_string());
                let l = lhs.ok_or_else(|| "lhs required for mode='rewrite_rule'".to_string())?;
                let r = rhs.ok_or_else(|| "rhs required for mode='rewrite_rule'".to_string())?;
                let s = seed_edges.ok_or_else(|| "seed_edges required for mode='rewrite_rule'".to_string())?;
                let rule = RewriteRule::new(rname, l, r, GaugeCouplingMode::PureTopological);
                let seed = Hypergraph::from_seed(&s, None, false);
                let evo = run_cosmology(seed, &rule, max_steps, max_edges, 4096, false);
                let pp = if probe_steps > 0 {
                    Some(run_discrete_pump_probe(&evo.final_graph, &rule, probe_steps, 4096))
                } else {
                    None
                };
                (evo.final_graph, None, pp)
            }
            other => {
                return Err(format!(
                    "Unknown photon background mode '{other}'. Expected 'string_net_3d', 'string_net_2d', or 'rewrite_rule'."
                ))
            }
        };

        let proj = build_spatial_projection(&hg);
        let empty_dag = crate::engine::CausalDag::new();
        let max_r = if mode.starts_with("string_net") {
            (box_l / 2).clamp(3, 7)
        } else {
            10
        };
        let geom = compute_geometry_report(&hg, &proj, &empty_dag, &[], max_r, 32);
        let complex = extract_hypergraph_2complex(&hg, coords_opt);

        let payload = serde_json::json!({
            "mode": mode,
            "geometry": {
                "num_vertices": geom.num_vertices,
                "num_hyperedges": geom.num_hyperedges,
                "hausdorff_dimension": geom.hausdorff_dimension,
                "mean_forman_ricci": geom.mean_forman_ricci,
                "std_forman_ricci": geom.std_forman_ricci,
                "connected_fraction": geom.connected_fraction,
            },
            "complex": complex,
            "pump_probe": pump_probe,
        });
        Ok(serde_json::to_string(&payload).unwrap())
    });

    out.map_err(PyValueError::new_err)
}

/// Generate and Rayon-screen a population batch of `RuleGenome`s (combining Big Bang expansion + annealing).
#[pyfunction]
#[pyo3(signature = (elites_json, batch_size = 600, generation = 0, rng_seed = 42, stage0_steps = 9, stage0_max_edges = 650, policy_json = None))]
fn evolve_and_screen_generation_json(
    py: Python<'_>,
    elites_json: &str,
    batch_size: usize,
    generation: u32,
    rng_seed: u64,
    stage0_steps: u32,
    stage0_max_edges: usize,
    policy_json: Option<&str>,
) -> PyResult<String> {
    let elites: Vec<RuleGenome> = serde_json::from_str(elites_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid elites_json: {e}")))?;
    let policy: MutationPolicy = if let Some(pj) = policy_json {
        serde_json::from_str(pj)
            .map_err(|e| PyValueError::new_err(format!("Invalid policy_json: {e}")))?
    } else {
        MutationPolicy::default()
    };

    let out = py.allow_threads(|| {
        let pop = generate_next_population(&elites, batch_size, generation, rng_seed, policy);
        let evals = screen_genomes_parallel(&pop, stage0_steps, stage0_max_edges, policy.enforce_strict_locality);
        serde_json::to_string(&evals).unwrap()
    });
    Ok(out)
}

/// Deeply simulate a single `RuleGenome` (with interleaved expansion + annealing) and return both its
/// full spacetime/gauge simulation payload AND its extracted 2-complex for Metal GPU photon testing!
#[pyfunction]
#[pyo3(signature = (genome_json, max_steps = 14, max_edges = 3200, max_events_per_step = 2048))]
fn simulate_genome_deep_json(
    py: Python<'_>,
    genome_json: &str,
    max_steps: u32,
    max_edges: usize,
    max_events_per_step: usize,
) -> PyResult<String> {
    let genome: RuleGenome = serde_json::from_str(genome_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid genome_json: {e}")))?;

    let out = py.allow_threads(|| {
        let evo = evolve_genome(&genome, max_steps, max_edges, max_events_per_step, false);
        let proj = build_spatial_projection(&evo.final_graph);
        let geom = compute_geometry_report(
            &evo.final_graph,
            &proj,
            &evo.causal_dag,
            &evo.history,
            10,
            40,
        );
        let complex = extract_hypergraph_2complex(&evo.final_graph, None);
        let relativity = analyze_causal_time_dilation(&evo.final_graph, &evo.causal_dag, &proj);
        let matter_comb = analyze_combinatorial_matter(
            &genome,
            (max_steps / 2).max(3),
            (max_steps / 2).max(4),
            max_edges,
        );
        let quantum_mw = analyze_quantum_multiway(&genome, 4, 48, 0.85);

        let projected_links: Vec<(usize, usize, [i16; 4])> = proj
            .edge_links
            .iter()
            .map(|&(u, v, g)| {
                (
                    u,
                    v,
                    [
                        g.u1 as i16,
                        g.su2 as i16,
                        g.su3 as i16,
                        g.chirality as i16,
                    ],
                )
            })
            .collect();

        let causal_links: Vec<(u32, u32)> = evo
            .causal_dag
            .events
            .iter()
            .flat_map(|ev| ev.parent_events.iter().map(move |&p| (p, ev.id)))
            .collect();

        let hyperedges_export: Vec<Vec<u32>> = evo
            .final_graph
            .alive_edge_ids
            .iter()
            .map(|&eid| evo.final_graph.edges[eid as usize].nodes.clone())
            .collect();

        let payload = serde_json::json!({
            "rule_name": genome.id,
            "decorated": evo.final_graph.decorated,
            "wl_hash_hex": format!("{:032x}", canonical_wl_hash(&evo.final_graph, 4)),
            "history": evo.history,
            "geometry": geom,
            "vertices": proj.vertices,
            "hyperedges_nodes": hyperedges_export,
            "projected_links": projected_links,
            "causal_links": causal_links,
            "num_causal_events": evo.causal_dag.events.len(),
            "complex": complex,
            "relativity_causal": relativity,
            "matter_combinatorial": matter_comb,
            "quantum_multiway": quantum_mw,
        });
        serde_json::to_string(&payload).unwrap()
    });
    Ok(out)
}

/// Direct calibration test entrypoint for Horodecki two-qubit Bell/CHSH evaluation on custom branch states.
#[pyfunction]
fn test_bell_chsh_calibration_json() -> PyResult<String> {
    // 1. Separable product state |0>_A |1>_B -> S_CHSH == 2.0
    let sep = vec![(
        C64::new(1.0, 0.0),
        [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
        [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
    )];
    let (c_sep, s_sep_qm, s_sep_cl) = compute_multiway_bell_entanglement(&sep);

    // 2. Maximally entangled singlet-like two-branch state (|01> - |10>) / sqrt(2):
    //    Coherent quantum S_CHSH == 2*sqrt(2) ~= 2.8284, whereas decohered classical mixture S_CHSH == 2.0!
    let s2 = 1.0 / 2.0f64.sqrt();
    let bell = vec![
        (
            C64::new(s2, 0.0),
            [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
            [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
        ),
        (
            C64::new(-s2, 0.0),
            [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
            [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
        ),
    ];
    let (c_bell, s_bell_qm, s_bell_cl) = compute_multiway_bell_entanglement(&bell);

    let res = serde_json::json!({
        "separable": {"concurrence": c_sep, "chsh_quantum": s_sep_qm, "chsh_classical": s_sep_cl},
        "entangled_singlet": {"concurrence": c_bell, "chsh_quantum": s_bell_qm, "chsh_classical": s_bell_cl},
    });
    Ok(serde_json::to_string(&res).unwrap())
}

#[pyfunction]
#[pyo3(signature = (genome_json, beta = 0.0, max_steps = 18, max_edges = 2200, max_events_per_step = 4096))]
fn simulate_boosted_foliation_json(
    py: Python<'_>,
    genome_json: &str,
    beta: f64,
    max_steps: u32,
    max_edges: usize,
    max_events_per_step: usize,
) -> PyResult<String> {
    let genome: RuleGenome = serde_json::from_str(genome_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid genome_json: {e}")))?;

    let out = py.allow_threads(|| {
        let evo = evolve_genome_boosted(&genome, beta, max_steps, max_edges, max_events_per_step);
        let proj = build_spatial_projection(&evo.final_graph);
        let geom = compute_geometry_report(
            &evo.final_graph,
            &proj,
            &evo.causal_dag,
            &evo.history,
            9,
            28,
        );
        let complex = extract_hypergraph_2complex(&evo.final_graph, None);
        let payload = serde_json::json!({
            "beta": beta,
            "geometry": geom,
            "complex": complex,
        });
        serde_json::to_string(&payload).unwrap()
    });
    Ok(out)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(simulate_universe_json, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_multiway_json, m)?)?;
    m.add_function(wrap_pyfunction!(verify_compile_down_json, m)?)?;
    m.add_function(wrap_pyfunction!(screen_rules_parallel_json, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_photon_background_json, m)?)?;
    m.add_function(wrap_pyfunction!(evolve_and_screen_generation_json, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_genome_deep_json, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_boosted_foliation_json, m)?)?;
    m.add_function(wrap_pyfunction!(test_bell_chsh_calibration_json, m)?)?;
    Ok(())
}
