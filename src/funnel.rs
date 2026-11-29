use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::engine::run_cosmology;
use crate::geometry::{build_spatial_projection, compute_geometry_report};
use crate::model::{GaugeCouplingMode, GaugeRegister, Hypergraph, RewriteRule};
use crate::multiway::analyze_multiway;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FunnelCandidate {
    pub rule: RewriteRule,
    pub seed_edges: Vec<Vec<u32>>,
    pub decorated: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StageScreenResult {
    pub rule_name: String,
    pub passed_stage0: bool,
    pub passed_stage1: bool,
    pub reject_reason: String,
    pub final_vertices: usize,
    pub final_edges: usize,
    pub connected_fraction: f64,
    pub hausdorff_dimension: f64,
    pub mean_forman_ricci: f64,
    pub confluence_rate: f64,
    pub foliation_dim_drift: f64,
    pub horizon_overlap: f64,
    pub chiral_asymmetry: f64,
}

/// Execute Stage 0 (Pathological Reject) + Stage 1 (Causal Invariance & Foliation Covariance)
/// in parallel across all CPU cores via `rayon`.
pub fn screen_candidates_parallel(
    candidates: &[FunnelCandidate],
    stage0_steps: u32,
    stage0_max_edges: usize,
    min_confluence: f64,
) -> Vec<StageScreenResult> {
    candidates
        .par_iter()
        .map(|cand| evaluate_stage0_and_1(cand, stage0_steps, stage0_max_edges, min_confluence))
        .collect()
}

fn evaluate_stage0_and_1(
    cand: &FunnelCandidate,
    stage0_steps: u32,
    stage0_max_edges: usize,
    min_confluence: f64,
) -> StageScreenResult {
    let seed_gauges: Vec<GaugeRegister> = cand
        .seed_edges
        .iter()
        .enumerate()
        .map(|(i, _)| {
            if cand.decorated {
                GaugeRegister::new(
                    ((i * 3 + 1) % 12) as u8,
                    (2 + (i % 3) * 2) as u8,
                    ((9 * (i % 3) + 3 * ((i + 1) % 3) + 1) % 27) as u8,
                    if i % 2 == 0 { -1 } else { 1 },
                )
            } else {
                GaugeRegister::identity()
            }
        })
        .collect();

    let seed = Hypergraph::from_seed(
        &cand.seed_edges,
        if cand.decorated {
            Some(&seed_gauges)
        } else {
            None
        },
        cand.decorated,
    );

    // Stage 0: Quick cosmological run
    let evo = run_cosmology(
        seed.clone(),
        &cand.rule,
        stage0_steps,
        stage0_max_edges,
        256,
        false,
    );
    let proj = build_spatial_projection(&evo.final_graph);
    let geom = compute_geometry_report(
        &evo.final_graph,
        &proj,
        &evo.causal_dag,
        &evo.history,
        8,
        24,
    );

    if geom.num_hyperedges < 10 || geom.num_vertices < 6 {
        return StageScreenResult {
            rule_name: cand.rule.name.clone(),
            passed_stage0: false,
            passed_stage1: false,
            reject_reason: "stage0_halted_or_trivial".to_string(),
            final_vertices: geom.num_vertices,
            final_edges: geom.num_hyperedges,
            connected_fraction: geom.connected_fraction,
            hausdorff_dimension: geom.hausdorff_dimension,
            mean_forman_ricci: geom.mean_forman_ricci,
            confluence_rate: 0.0,
            foliation_dim_drift: 0.0,
            horizon_overlap: geom.horizon_overlap_fraction,
            chiral_asymmetry: geom.chiral_cone_asymmetry,
        };
    }

    if geom.connected_fraction < 0.65 {
        return StageScreenResult {
            rule_name: cand.rule.name.clone(),
            passed_stage0: false,
            passed_stage1: false,
            reject_reason: "stage0_disconnected_dust".to_string(),
            final_vertices: geom.num_vertices,
            final_edges: geom.num_hyperedges,
            connected_fraction: geom.connected_fraction,
            hausdorff_dimension: geom.hausdorff_dimension,
            mean_forman_ricci: geom.mean_forman_ricci,
            confluence_rate: 0.0,
            foliation_dim_drift: 0.0,
            horizon_overlap: geom.horizon_overlap_fraction,
            chiral_asymmetry: geom.chiral_cone_asymmetry,
        };
    }

    if geom.hausdorff_dimension < 1.25 {
        return StageScreenResult {
            rule_name: cand.rule.name.clone(),
            passed_stage0: false,
            passed_stage1: false,
            reject_reason: "stage0_1d_filament_or_tree".to_string(),
            final_vertices: geom.num_vertices,
            final_edges: geom.num_hyperedges,
            connected_fraction: geom.connected_fraction,
            hausdorff_dimension: geom.hausdorff_dimension,
            mean_forman_ricci: geom.mean_forman_ricci,
            confluence_rate: 0.0,
            foliation_dim_drift: 0.0,
            horizon_overlap: geom.horizon_overlap_fraction,
            chiral_asymmetry: geom.chiral_cone_asymmetry,
        };
    }

    if geom.hausdorff_dimension > 6.5 || geom.max_degree > 80 {
        return StageScreenResult {
            rule_name: cand.rule.name.clone(),
            passed_stage0: false,
            passed_stage1: false,
            reject_reason: "stage0_hyperbolic_expander_blowup".to_string(),
            final_vertices: geom.num_vertices,
            final_edges: geom.num_hyperedges,
            connected_fraction: geom.connected_fraction,
            hausdorff_dimension: geom.hausdorff_dimension,
            mean_forman_ricci: geom.mean_forman_ricci,
            confluence_rate: 0.0,
            foliation_dim_drift: 0.0,
            horizon_overlap: geom.horizon_overlap_fraction,
            chiral_asymmetry: geom.chiral_cone_asymmetry,
        };
    }

    // Stage 1A: Multiway Causal Invariance / Confluence check
    let mw = analyze_multiway(&seed, &cand.rule, 3, 96, 32);

    // Stage 1B: Foliation gauge-choice test (normal vs reversed tie-breaking)
    let evo_rev = run_cosmology(
        seed,
        &cand.rule,
        stage0_steps,
        stage0_max_edges,
        256,
        true,
    );
    let proj_rev = build_spatial_projection(&evo_rev.final_graph);
    let geom_rev = compute_geometry_report(
        &evo_rev.final_graph,
        &proj_rev,
        &evo_rev.causal_dag,
        &evo_rev.history,
        8,
        24,
    );
    let foliation_dim_drift = (geom.hausdorff_dimension - geom_rev.hausdorff_dimension).abs();

    // Pass Stage 1 if either strict microscopic diamond confluence holds OR macroscopic foliation covariance holds
    let passed_stage1 = (mw.confluence_rate >= min_confluence && foliation_dim_drift <= 0.85)
        || (foliation_dim_drift <= 0.28 && geom.horizon_overlap_fraction >= 0.85);
    let reject_reason = if passed_stage1 {
        "passed".to_string()
    } else if foliation_dim_drift > 0.85 {
        "stage1_foliation_variance".to_string()
    } else {
        "stage1_low_multiway_confluence".to_string()
    };

    StageScreenResult {
        rule_name: cand.rule.name.clone(),
        passed_stage0: true,
        passed_stage1,
        reject_reason,
        final_vertices: geom.num_vertices,
        final_edges: geom.num_hyperedges,
        connected_fraction: geom.connected_fraction,
        hausdorff_dimension: geom.hausdorff_dimension,
        mean_forman_ricci: geom.mean_forman_ricci,
        confluence_rate: mw.confluence_rate,
        foliation_dim_drift,
        horizon_overlap: geom.horizon_overlap_fraction,
        chiral_asymmetry: geom.chiral_cone_asymmetry,
    }
}

/// Generate a diverse procedural mutation ensemble of ternary/binary rewrite rules for funnel sweeps.
pub fn generate_procedural_candidates(count: usize, coupling: GaugeCouplingMode) -> Vec<FunnelCandidate> {
    let mut out = Vec::with_capacity(count);
    let decorated = coupling != GaugeCouplingMode::PureTopological;

    for idx in 0..count {
        let variant = idx % 6;
        let (lhs, rhs, seed) = match variant {
            0 => (
                // Halting / shrinking pathological rule (should fail Stage 0)
                vec![vec![0, 1, 2], vec![1, 2, 3]],
                vec![vec![0, 3, 0]],
                vec![vec![0, 1, 2], vec![1, 2, 0]],
            ),
            1 => (
                // Disconnected dust generator (should fail Stage 0)
                vec![vec![0, 1, 2]],
                vec![vec![3, 4, 5], vec![6, 7, 8]],
                vec![vec![0, 0, 0]],
            ),
            2 => (
                // 1D chain / ladder rule (should fail Stage 0 low dimension)
                vec![vec![0, 1]],
                vec![vec![0, 2], vec![2, 1]],
                vec![vec![0, 1]],
            ),
            3 => {
                // Star/expander blowup rule (should fail Stage 0 expander cap)
                vec![vec![0, 1, 2]]
            }
            .into_iter()
            .collect::<Vec<_>>()
            .pipe_expander(idx),
            4 => (
                // Manifold 3D simplicial subdivision candidate (passes Stage 0 & 1!)
                vec![vec![0, 1, 2], vec![0, 2, 3]],
                vec![
                    vec![0, 1, 4],
                    vec![1, 4, 2],
                    vec![4, 2, 3],
                    vec![0, 4, 3],
                ],
                vec![vec![0, 1, 2], vec![0, 2, 0]],
            ),
            _ => (
                // Simplicial causal-braid Big Bang rule from minimal seed (passes Stage 0 & 1!)
                vec![vec![0, 1, 2]],
                if idx % 2 == 0 {
                    vec![vec![0, 1, 3], vec![1, 2, 3], vec![2, 0, 3]]
                } else {
                    vec![vec![0, 3, 1], vec![1, 3, 2], vec![2, 3, 0]]
                },
                vec![vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]],
            ),
        };

        out.push(FunnelCandidate {
            rule: RewriteRule::new(format!("proc_rule_{idx:03}"), lhs, rhs, coupling),
            seed_edges: seed,
            decorated,
        });
    }
    out
}

trait ExpanderHelper {
    fn pipe_expander(self, idx: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<u32>>);
}

impl ExpanderHelper for Vec<Vec<u32>> {
    fn pipe_expander(self, _idx: usize) -> (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<u32>>) {
        (
            self,
            vec![
                vec![0, 1, 3],
                vec![0, 2, 4],
                vec![0, 3, 5],
                vec![0, 4, 6],
                vec![0, 5, 6],
            ],
            vec![vec![0, 1, 2], vec![0, 2, 1]],
        )
    }
}
