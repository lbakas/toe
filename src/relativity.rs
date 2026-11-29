use serde::{Deserialize, Serialize};

use crate::engine::CausalDag;
use crate::geometry::SpatialProjection;
use crate::model::Hypergraph;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CausalRelativityReport {
    pub mass_defect_vertex: usize,
    pub core_mean_degree: f64,
    pub vacuum_mean_degree: f64,
    pub core_proper_time_lapse: f64,
    pub vacuum_proper_time_lapse: f64,
    pub gravitational_redshift_z: f64,
    pub time_dilation_verified: bool,
}

/// Measure emergent gravitational proper-time dilation (Gorard lapse effect) around the heaviest
/// localized topological mass defect in `hg`:
///
/// In generational causal foliations (`step_foliation`), overlapping hyperedges inside a dense mass knot
/// compete for non-overlapping rewrites, delaying their local `birth_step` refresh rate (`lapse < 1.0`)
/// relative to low-density asymptotic flat vacuum (`lapse -> 1.0`).
pub fn analyze_causal_time_dilation(
    hg: &Hypergraph,
    _dag: &CausalDag,
    proj: &SpatialProjection,
) -> CausalRelativityReport {
    let n = proj.vertices.len();
    if n < 4 || hg.step == 0 {
        return CausalRelativityReport {
            mass_defect_vertex: 0,
            core_mean_degree: 0.0,
            vacuum_mean_degree: 0.0,
            core_proper_time_lapse: 1.0,
            vacuum_proper_time_lapse: 1.0,
            gravitational_redshift_z: 0.0,
            time_dilation_verified: false,
        };
    }

    // Score local gravitational mass density (degree + clustering triangles) at every vertex
    let mut mass_scores: Vec<(usize, f64)> = Vec::with_capacity(n);
    for u in 0..n {
        let nbrs = &proj.adj[u];
        let k = nbrs.len();
        let mut tri = 0usize;
        for i in 0..k.min(24) {
            for j in (i + 1)..k.min(24) {
                if proj.adj[nbrs[i]].binary_search(&nbrs[j]).is_ok() {
                    tri += 1;
                }
            }
        }
        mass_scores.push((u, (k as f64) + 0.5 * (tri as f64)));
    }
    mass_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let best_u = mass_scores[0].0;

    // Top 8% heaviest vertices form the high-density defect core; bottom 45% form low-density asymptotic vacuum
    let core_count = (n / 12).clamp(1, 32);
    let vac_count = (n * 45 / 100).max(1);

    let t_max = hg.step.max(1) as f64;
    let mut vertex_lapse = vec![1.0f64; n];
    for (u_idx, &orig_vid) in proj.vertices.iter().enumerate() {
        if let Some(eids) = hg.vertex_adj.get(orig_vid as usize) {
            if !eids.is_empty() {
                let mean_birth: f64 = eids
                    .iter()
                    .map(|&eid| hg.edges[eid as usize].birth_step as f64)
                    .sum::<f64>()
                    / (eids.len() as f64);
                vertex_lapse[u_idx] = ((mean_birth + 1.0) / (t_max + 1.0)).clamp(0.05, 1.0);
            }
        }
    }

    let core_lapses: Vec<f64> = mass_scores[..core_count].iter().map(|&(u, _)| vertex_lapse[u]).collect();
    let core_degs: Vec<f64> = mass_scores[..core_count].iter().map(|&(u, _)| proj.adj[u].len() as f64).collect();

    let vac_slice = &mass_scores[(n - vac_count)..];
    let vac_lapses: Vec<f64> = vac_slice.iter().map(|&(u, _)| vertex_lapse[u]).collect();
    let vac_degs: Vec<f64> = vac_slice.iter().map(|&(u, _)| proj.adj[u].len() as f64).collect();

    let alpha_core = if core_lapses.is_empty() {
        1.0
    } else {
        core_lapses.iter().sum::<f64>() / core_lapses.len() as f64
    };
    let alpha_vac = if vac_lapses.is_empty() {
        1.0
    } else {
        vac_lapses.iter().sum::<f64>() / vac_lapses.len() as f64
    };
    let core_deg = if core_degs.is_empty() {
        0.0
    } else {
        core_degs.iter().sum::<f64>() / core_degs.len() as f64
    };
    let vac_deg = if vac_degs.is_empty() {
        0.0
    } else {
        vac_degs.iter().sum::<f64>() / vac_degs.len() as f64
    };

    // Gravitational redshift z = alpha_vac / alpha_core - 1 (> 0 when dense core ticks slower than flat vacuum!)
    let z_grav = (alpha_vac / alpha_core.max(1e-6)) - 1.0;

    CausalRelativityReport {
        mass_defect_vertex: best_u,
        core_mean_degree: core_deg,
        vacuum_mean_degree: vac_deg,
        core_proper_time_lapse: alpha_core,
        vacuum_proper_time_lapse: alpha_vac,
        gravitational_redshift_z: z_grav,
        time_dilation_verified: z_grav > 0.01 && core_deg > vac_deg,
    }
}
