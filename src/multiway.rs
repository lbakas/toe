use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::engine::{apply_match, find_all_matches};
use crate::model::{Hypergraph, RewriteRule};

/// Compute an isomorphism-invariant 128-bit Weisfeiler-Lehman hash over the colored bipartite Levi graph
/// of `hg` (preserving hyperedge tuple slot order and optional Standard Model `GaugeRegister` states).
pub fn canonical_wl_hash(hg: &Hypergraph, rounds: usize) -> u128 {
    let active_verts = hg.active_vertices();
    let num_v = active_verts.len();
    let num_e = hg.alive_edge_ids.len();
    if num_e == 0 {
        return 0;
    }

    let mut v_idx_map = HashMap::with_capacity(num_v);
    for (idx, &v) in active_verts.iter().enumerate() {
        v_idx_map.insert(v, idx);
    }

    // Node colors: [0..num_v) are vertices, [num_v..num_v+num_e) are active hyperedges
    let mut v_colors = vec![0u128; num_v];
    let mut e_colors = vec![0u128; num_e];

    for (vi, &v) in active_verts.iter().enumerate() {
        let deg = hg.vertex_adj[v as usize].len() as u64;
        let mut hasher = blake3::Hasher::new();
        hasher.update(&[1u8]); // vertex tag
        hasher.update(&deg.to_le_bytes());
        v_colors[vi] = digest_to_u128(&hasher);
    }

    let mut e_incidences: Vec<Vec<(u16, usize)>> = Vec::with_capacity(num_e);
    let mut v_incidences: Vec<Vec<(u16, usize)>> = vec![Vec::new(); num_v];

    for (ei, &eid) in hg.alive_edge_ids.iter().enumerate() {
        let e = &hg.edges[eid as usize];
        let mut hasher = blake3::Hasher::new();
        hasher.update(&[2u8]); // hyperedge tag
        hasher.update(&(e.nodes.len() as u32).to_le_bytes());
        if hg.decorated {
            hasher.update(&[e.gauge.u1, e.gauge.su2, e.gauge.su3, e.gauge.chirality as u8]);
        }
        e_colors[ei] = digest_to_u128(&hasher);

        let mut inc = Vec::with_capacity(e.nodes.len());
        for (slot, &v) in e.nodes.iter().enumerate() {
            let vi = v_idx_map[&v];
            inc.push((slot as u16, vi));
            v_incidences[vi].push((slot as u16, ei));
        }
        e_incidences.push(inc);
    }

    for _ in 0..rounds {
        let mut next_v = vec![0u128; num_v];
        let mut next_e = vec![0u128; num_e];

        for vi in 0..num_v {
            let mut multiset: Vec<(u16, u128)> = v_incidences[vi]
                .iter()
                .map(|&(slot, ei)| (slot, e_colors[ei]))
                .collect();
            multiset.sort_unstable();
            let mut hasher = blake3::Hasher::new();
            hasher.update(&[3u8]);
            hasher.update(&v_colors[vi].to_le_bytes());
            for (slot, col) in multiset {
                hasher.update(&slot.to_le_bytes());
                hasher.update(&col.to_le_bytes());
            }
            next_v[vi] = digest_to_u128(&hasher);
        }

        for ei in 0..num_e {
            let mut hasher = blake3::Hasher::new();
            hasher.update(&[4u8]);
            hasher.update(&e_colors[ei].to_le_bytes());
            // Ordered hyperedge: slot order is intrinsic, so iterate in exact tuple order!
            for &(slot, vi) in &e_incidences[ei] {
                hasher.update(&slot.to_le_bytes());
                hasher.update(&next_v[vi].to_le_bytes());
            }
            next_e[ei] = digest_to_u128(&hasher);
        }

        v_colors = next_v;
        e_colors = next_e;
    }

    v_colors.sort_unstable();
    e_colors.sort_unstable();

    let mut final_hasher = blake3::Hasher::new();
    final_hasher.update(&(num_v as u64).to_le_bytes());
    final_hasher.update(&(num_e as u64).to_le_bytes());
    for c in v_colors {
        final_hasher.update(&c.to_le_bytes());
    }
    for c in e_colors {
        final_hasher.update(&c.to_le_bytes());
    }
    digest_to_u128(&final_hasher)
}

/// Compute local vertex color orbit sizes after WL refinement to detect emergent discrete automorphism symmetries!
/// Vertices sharing identical multi-round WL structural colors belong to candidate local symmetry orbits.
pub fn wl_vertex_orbit_spectrum(hg: &Hypergraph, rounds: usize) -> HashMap<usize, usize> {
    let active_verts = hg.active_vertices();
    let num_v = active_verts.len();
    let num_e = hg.alive_edge_ids.len();
    if num_v == 0 || num_e == 0 {
        return HashMap::new();
    }

    let mut v_idx_map = HashMap::with_capacity(num_v);
    for (idx, &v) in active_verts.iter().enumerate() {
        v_idx_map.insert(v, idx);
    }

    let mut v_colors = vec![0u128; num_v];
    let mut e_colors = vec![0u128; num_e];
    let mut e_incidences: Vec<Vec<(u16, usize)>> = Vec::with_capacity(num_e);
    let mut v_incidences: Vec<Vec<(u16, usize)>> = vec![Vec::new(); num_v];

    for (vi, &v) in active_verts.iter().enumerate() {
        v_colors[vi] = hg.vertex_adj[v as usize].len() as u128;
    }
    for (ei, &eid) in hg.alive_edge_ids.iter().enumerate() {
        let e = &hg.edges[eid as usize];
        e_colors[ei] = e.nodes.len() as u128;
        let mut inc = Vec::with_capacity(e.nodes.len());
        for (slot, &v) in e.nodes.iter().enumerate() {
            let vi = v_idx_map[&v];
            inc.push((slot as u16, vi));
            v_incidences[vi].push((slot as u16, ei));
        }
        e_incidences.push(inc);
    }

    for _ in 0..rounds {
        let mut next_v = vec![0u128; num_v];
        let mut next_e = vec![0u128; num_e];
        for vi in 0..num_v {
            let mut ms: Vec<(u16, u128)> = v_incidences[vi]
                .iter()
                .map(|&(s, ei)| (s, e_colors[ei]))
                .collect();
            ms.sort_unstable();
            let mut h = blake3::Hasher::new();
            h.update(&v_colors[vi].to_le_bytes());
            for (s, c) in ms {
                h.update(&s.to_le_bytes());
                h.update(&c.to_le_bytes());
            }
            next_v[vi] = digest_to_u128(&h);
        }
        for ei in 0..num_e {
            let mut h = blake3::Hasher::new();
            h.update(&e_colors[ei].to_le_bytes());
            for &(s, vi) in &e_incidences[ei] {
                h.update(&s.to_le_bytes());
                h.update(&next_v[vi].to_le_bytes());
            }
            next_e[ei] = digest_to_u128(&h);
        }
        v_colors = next_v;
        e_colors = next_e;
    }

    let mut color_counts: HashMap<u128, usize> = HashMap::new();
    for c in v_colors {
        *color_counts.entry(c).or_insert(0) += 1;
    }
    let mut orbit_hist: HashMap<usize, usize> = HashMap::new();
    for (_, sz) in color_counts {
        *orbit_hist.entry(sz).or_insert(0) += 1;
    }
    orbit_hist
}

#[inline]
fn digest_to_u128(hasher: &blake3::Hasher) -> u128 {
    let bytes = hasher.finalize();
    let mut arr = [0u8; 16];
    arr.copy_from_slice(&bytes.as_bytes()[..16]);
    u128::from_le_bytes(arr)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiwaySummary {
    pub depth: u32,
    pub total_unique_states: usize,
    pub total_transitions: usize,
    pub states_per_layer: Vec<usize>,
    pub critical_pairs_tested: usize,
    pub reconvergent_pairs: usize,
    pub confluence_rate: f64,
    pub branchial_edges: usize,
    pub branchial_clustering: f64,
}

/// Explore the multiway evolution system up to `max_depth` single-event steps, deduplicating isomorphic
/// hypergraphs via Weisfeiler-Lehman canonical hashes and measuring Causal Invariance (diamond confluence)
/// and Branchial Graph connectivity.
pub fn analyze_multiway(
    seed: &Hypergraph,
    rule: &RewriteRule,
    max_depth: u32,
    max_states_per_layer: usize,
    max_branches_per_state: usize,
) -> MultiwaySummary {
    let root_hash = canonical_wl_hash(seed, 4);
    let mut state_graphs: HashMap<u128, Hypergraph> = HashMap::new();
    state_graphs.insert(root_hash, seed.clone());

    let mut children_map: HashMap<u128, HashSet<u128>> = HashMap::new();
    let mut current_layer: Vec<u128> = vec![root_hash];
    let mut states_per_layer = vec![1usize];
    let mut total_transitions = 0usize;

    for depth in 0..max_depth {
        let mut next_layer_set: Vec<u128> = Vec::new();
        let mut next_seen: HashSet<u128> = HashSet::new();

        for &shash in &current_layer {
            let parent_hg = state_graphs[&shash].clone();
            let matches = find_all_matches(&parent_hg, rule, max_branches_per_state);
            for m in matches {
                let mut child_hg = parent_hg.clone();
                apply_match(&mut child_hg, rule, &m, depth + 1, None);
                child_hg.step = depth + 1;
                let chash = canonical_wl_hash(&child_hg, 4);

                total_transitions += 1;
                children_map.entry(shash).or_default().insert(chash);

                if !state_graphs.contains_key(&chash) && next_layer_set.len() < max_states_per_layer {
                    state_graphs.insert(chash, child_hg);
                }
                if state_graphs.contains_key(&chash) && next_seen.insert(chash) {
                    next_layer_set.push(chash);
                }
            }
        }

        if next_layer_set.is_empty() {
            break;
        }
        states_per_layer.push(next_layer_set.len());
        current_layer = next_layer_set;
    }

    // Evaluate diamond confluence (Newman's local confluence test: u -> v1, u -> v2 => exists w: v1 ->* w & v2 ->* w)
    let mut critical_pairs_tested = 0usize;
    let mut reconvergent_pairs = 0usize;
    let mut branchial_adj: HashMap<u128, HashSet<u128>> = HashMap::new();

    for children in children_map.values() {
        let cvec: Vec<u128> = children.iter().copied().collect();
        for i in 0..cvec.len() {
            for j in (i + 1)..cvec.len() {
                let c1 = cvec[i];
                let c2 = cvec[j];
                branchial_adj.entry(c1).or_default().insert(c2);
                branchial_adj.entry(c2).or_default().insert(c1);

                // Only score pairs whose children were themselves expanded (not at the cutoff boundary)
                let g1 = children_map.get(&c1);
                let g2 = children_map.get(&c2);
                if let (Some(s1), Some(s2)) = (g1, g2) {
                    critical_pairs_tested += 1;
                    // Check 1-step diamond convergence (or 2-step if available)
                    let mut reach1 = s1.clone();
                    for &x in s1 {
                        if let Some(sx) = children_map.get(&x) {
                            reach1.extend(sx.iter().copied());
                        }
                    }
                    let mut reach2 = s2.clone();
                    for &y in s2 {
                        if let Some(sy) = children_map.get(&y) {
                            reach2.extend(sy.iter().copied());
                        }
                    }
                    if reach1.intersection(&reach2).next().is_some() {
                        reconvergent_pairs += 1;
                    }
                }
            }
        }
    }

    // If a rule is deterministic up to isomorphism (every state produces 1 canonical child), it is trivially 100% confluent!
    let confluence_rate = if critical_pairs_tested > 0 {
        reconvergent_pairs as f64 / critical_pairs_tested as f64
    } else if total_transitions > 0 {
        1.0
    } else {
        0.0
    };

    let branchial_edges: usize = branchial_adj.values().map(|s| s.len()).sum::<usize>() / 2;
    let branchial_clustering = compute_clustering(&branchial_adj);

    MultiwaySummary {
        depth: (states_per_layer.len().saturating_sub(1)) as u32,
        total_unique_states: state_graphs.len(),
        total_transitions,
        states_per_layer,
        critical_pairs_tested,
        reconvergent_pairs,
        confluence_rate,
        branchial_edges,
        branchial_clustering,
    }
}

fn compute_clustering(adj: &HashMap<u128, HashSet<u128>>) -> f64 {
    if adj.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    for nbrs in adj.values() {
        let k = nbrs.len();
        if k < 2 {
            continue;
        }
        let nvec: Vec<u128> = nbrs.iter().copied().collect();
        let mut links = 0usize;
        for i in 0..k {
            for j in (i + 1)..k {
                if adj
                    .get(&nvec[i])
                    .map(|s| s.contains(&nvec[j]))
                    .unwrap_or(false)
                {
                    links += 1;
                }
            }
        }
        sum += (2.0 * links as f64) / ((k * (k - 1)) as f64);
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}
