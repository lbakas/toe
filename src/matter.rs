use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::engine::{step_foliation, step_stellar_3d};
use crate::geometry::build_spatial_projection;
use crate::model::{GaugeCouplingMode, GaugeRegister, Hypergraph, RewriteRule};
use crate::search::RuleGenome;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CombinatorialMatterReport {
    pub steps_tracked: u32,
    pub net_topological_charge: i64,
    pub charge_conserved_exact: bool,
    pub open_endpoint_dipoles: usize,
    pub persistent_solitons: usize,
    pub max_soliton_lifetime: u32,
    pub soliton_survival_ratio: f64,
    pub mean_worldline_speed: f64,
    pub subluminal_fraction: f64,
}

/// Track localized topological defects (braided high-clustering cores & open-string charge endpoints)
/// across cosmological rewrite generations to measure:
/// 1. Exact global topological charge conservation (`sum_v Q(v) == 0`)
/// 2. Persistent worldline survival across generations
/// 3. Sub-luminal worldline hop speed (`0 <= v_soliton < c_causal = 1.0` hop/step)
pub fn analyze_combinatorial_matter(
    genome: &RuleGenome,
    warmup_steps: u32,
    track_steps: u32,
    max_edges: usize,
) -> CombinatorialMatterReport {
    let coupling = genome.coupling_mode();
    let decorated = coupling != GaugeCouplingMode::PureTopological;
    let grow_rule = RewriteRule::new(
        format!("{}_grow", genome.id),
        genome.grow_lhs.clone(),
        genome.grow_rhs.clone(),
        coupling,
    );
    let anneal_rule = match (&genome.anneal_lhs, &genome.anneal_rhs) {
        (Some(al), Some(ar)) => Some(RewriteRule::new(
            format!("{}_anneal", genome.id),
            al.clone(),
            ar.clone(),
            coupling,
        )),
        _ => None,
    };

    let seed_gauges: Vec<GaugeRegister> = genome
        .seed_edges
        .iter()
        .enumerate()
        .map(|(i, _)| {
            if decorated {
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

    let mut hg = Hypergraph::from_seed(
        &genome.seed_edges,
        if decorated { Some(&seed_gauges) } else { None },
        decorated,
    );

    let anneal_period = genome.anneal_every.max(1);
    for s in 1..=warmup_steps {
        if hg.num_alive_edges() >= max_edges || hg.num_alive_edges() == 0 {
            break;
        }
        if genome.stellar_3d {
            step_stellar_3d(&mut hg, coupling, genome.braid_variant, None, 1024, false, genome.valence_cap);
        } else {
            step_foliation(&mut hg, &grow_rule, None, 1024, false);
        }
        if let Some(ref ar) = anneal_rule {
            if s % anneal_period == 0 && hg.num_alive_edges() > 4 {
                step_foliation(&mut hg, ar, None, 512, false);
            }
        }
    }

    // Active soliton worldlines: `(current_vertex_id, lifetime_steps, cumulative_hops)`
    let mut active_tracks: Vec<(u32, u32, u32)> = detect_defect_vertices(&hg)
        .into_iter()
        .map(|v| (v, 1, 0))
        .collect();
    let mut finished_tracks: Vec<(u32, u32)> = Vec::new();
    let mut charge_conserved_all = true;
    let mut actual_tracked = 0u32;

    for s in 1..=track_steps {
        if hg.num_alive_edges() >= max_edges || hg.num_alive_edges() == 0 {
            break;
        }
        let prev_adj = build_vertex_id_neighbors(&hg);

        let mut evs = if genome.stellar_3d {
            step_stellar_3d(&mut hg, coupling, genome.braid_variant, None, 1024, false, genome.valence_cap)
        } else {
            step_foliation(&mut hg, &grow_rule, None, 1024, false)
        };
        if let Some(ref ar) = anneal_rule {
            if (warmup_steps + s) % anneal_period == 0 && hg.num_alive_edges() > 4 {
                evs += step_foliation(&mut hg, ar, None, 512, false);
            }
        }
        if evs == 0 {
            break;
        }
        actual_tracked += 1;

        let (net_q, _) = compute_endpoint_charges(&hg);
        if net_q != 0 {
            charge_conserved_all = false;
        }

        let new_defects: HashSet<u32> = detect_defect_vertices(&hg).into_iter().collect();
        let mut claimed_new: HashSet<u32> = HashSet::new();
        let mut next_tracks: Vec<(u32, u32, u32)> = Vec::new();

        for (v_old, life, hops) in active_tracks {
            // 0-hop rest survival: same vertex remains a localized defect core
            if new_defects.contains(&v_old) && claimed_new.insert(v_old) {
                next_tracks.push((v_old, life + 1, hops));
                continue;
            }
            // 1-hop sub-luminal propagation: defect core hopped to an immediate neighbor
            let mut matched_nbr = None;
            if let Some(nbrs) = prev_adj.get(&v_old) {
                for &nv in nbrs {
                    if new_defects.contains(&nv) && !claimed_new.contains(&nv) {
                        matched_nbr = Some(nv);
                        break;
                    }
                }
            }
            if let Some(nv) = matched_nbr {
                claimed_new.insert(nv);
                next_tracks.push((nv, life + 1, hops + 1));
            } else {
                finished_tracks.push((life, hops));
            }
        }

        // Newly nucleated defect cores
        for &nv in &new_defects {
            if !claimed_new.contains(&nv) && next_tracks.len() < 128 {
                next_tracks.push((nv, 1, 0));
            }
        }
        active_tracks = next_tracks;
    }

    for (_, life, hops) in active_tracks {
        finished_tracks.push((life, hops));
    }

    let (final_net_q, dipoles) = compute_endpoint_charges(&hg);
    if final_net_q != 0 {
        charge_conserved_all = false;
    }

    let min_persistent_life = ((actual_tracked + 1) / 2).max(2);
    let persistent: Vec<(u32, u32)> = finished_tracks
        .iter()
        .copied()
        .filter(|&(life, _)| life >= min_persistent_life)
        .collect();

    let max_life = finished_tracks.iter().map(|&(l, _)| l).max().unwrap_or(0);
    let survival_ratio = if actual_tracked == 0 {
        0.0
    } else {
        (max_life.saturating_sub(1) as f64 / actual_tracked as f64).min(1.0)
    };

    let (mean_speed, sublum_frac) = if persistent.is_empty() {
        (0.0, 0.0)
    } else {
        let speeds: Vec<f64> = persistent
            .iter()
            .map(|&(life, hops)| {
                let dt = (life.saturating_sub(1)).max(1) as f64;
                hops as f64 / dt
            })
            .collect();
        let ms = speeds.iter().sum::<f64>() / speeds.len() as f64;
        // Strict causal cone speed per step on local neighborhood is 1.0 hop/step; sub-luminal means v < 0.95!
        let sub = speeds.iter().filter(|&&v| v < 0.95).count() as f64 / speeds.len() as f64;
        (ms, sub)
    };

    CombinatorialMatterReport {
        steps_tracked: actual_tracked,
        net_topological_charge: final_net_q,
        charge_conserved_exact: charge_conserved_all,
        open_endpoint_dipoles: dipoles,
        persistent_solitons: persistent.len(),
        max_soliton_lifetime: max_life,
        soliton_survival_ratio: survival_ratio,
        mean_worldline_speed: mean_speed,
        subluminal_fraction: sublum_frac,
    }
}

/// Oriented 1-chain boundary operator on hyperedge spines: every ordered hyperedge `(v_0, ..., v_{k-1})`
/// carries source charge `+1` at `v_0` and sink charge `-1` at `v_{k-1}`.
/// Global sum `sum_v Q(v) == 0` identically (topological charge conservation), while vertices with `Q(v) != 0`
/// act as quantized open-string matter/antimatter endpoints!
fn compute_endpoint_charges(hg: &Hypergraph) -> (i64, usize) {
    let mut charges: HashMap<u32, i64> = HashMap::new();
    for &eid in &hg.alive_edge_ids {
        let nodes = &hg.edges[eid as usize].nodes;
        if nodes.len() >= 2 {
            let u = nodes[0];
            let v = *nodes.last().unwrap();
            *charges.entry(u).or_insert(0) += 1;
            *charges.entry(v).or_insert(0) -= 1;
        }
    }
    let net: i64 = charges.values().sum();
    let pos_poles: usize = charges.values().filter(|&&q| q > 0).count();
    (net, pos_poles)
}

fn detect_defect_vertices(hg: &Hypergraph) -> Vec<u32> {
    let proj = build_spatial_projection(hg);
    let n = proj.vertices.len();
    if n == 0 {
        return Vec::new();
    }
    let mean_deg = proj.adj.iter().map(|a| a.len()).sum::<usize>() as f64 / n as f64;
    let deg_thresh = (mean_deg * 1.55).max(mean_deg + 1.8);

    let mut out = Vec::new();
    for (u, nbrs) in proj.adj.iter().enumerate() {
        let k = nbrs.len();
        if k >= 3 && (k as f64) >= deg_thresh {
            let mut tri = 0usize;
            for i in 0..k {
                for j in (i + 1)..k {
                    if proj.adj[nbrs[i]].binary_search(&nbrs[j]).is_ok() {
                        tri += 1;
                    }
                }
            }
            let clust = (2.0 * tri as f64) / ((k * (k - 1)) as f64);
            if clust >= 0.22 {
                out.push(proj.vertices[u]);
            }
        }
    }
    // Fallback: if degree is ultra-regular, track open-string topological charge poles |Q(v)| >= 2!
    if out.is_empty() {
        let mut charges: HashMap<u32, i64> = HashMap::new();
        for &eid in &hg.alive_edge_ids {
            let nodes = &hg.edges[eid as usize].nodes;
            if nodes.len() >= 2 {
                *charges.entry(nodes[0]).or_insert(0) += 1;
                *charges.entry(*nodes.last().unwrap()).or_insert(0) -= 1;
            }
        }
        let mut poles: Vec<(u32, i64)> = charges
            .into_iter()
            .filter(|&(_, q)| q.abs() >= 2)
            .collect();
        poles.sort_by_key(|&(v, q)| (-q.abs(), v));
        for (v, _) in poles.into_iter().take(32) {
            out.push(v);
        }
    }
    out
}

fn build_vertex_id_neighbors(hg: &Hypergraph) -> HashMap<u32, Vec<u32>> {
    let mut map: HashMap<u32, HashSet<u32>> = HashMap::new();
    for &eid in &hg.alive_edge_ids {
        let nodes = &hg.edges[eid as usize].nodes;
        for i in 0..nodes.len() {
            for j in (i + 1)..nodes.len() {
                if nodes[i] != nodes[j] {
                    map.entry(nodes[i]).or_default().insert(nodes[j]);
                    map.entry(nodes[j]).or_default().insert(nodes[i]);
                }
            }
        }
    }
    let _ = VecDeque::<u32>::new();
    map.into_iter()
        .map(|(k, s)| {
            let mut v: Vec<u32> = s.into_iter().collect();
            v.sort_unstable();
            (k, v)
        })
        .collect()
}
