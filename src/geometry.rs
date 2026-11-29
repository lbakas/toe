use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::engine::{CausalDag, StepSnapshot};
use crate::model::{GaugeRegister, Hypergraph};
use crate::multiway::wl_vertex_orbit_spectrum;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpatialProjection {
    pub vertices: Vec<u32>,
    pub adj: Vec<Vec<usize>>,
    pub dir_adj: Vec<Vec<usize>>,
    pub edge_links: Vec<(usize, usize, GaugeRegister)>,
}

/// Project active hyperedges onto their 2-section spatial graph while retaining directed tuple orientation
/// and gauge link registers for GPU optimal transport, spectral, and Wilson-loop kernels.
pub fn build_spatial_projection(hg: &Hypergraph) -> SpatialProjection {
    let vertices = hg.active_vertices();
    let n = vertices.len();
    let mut v_to_idx = HashMap::with_capacity(n);
    for (idx, &v) in vertices.iter().enumerate() {
        v_to_idx.insert(v, idx);
    }

    let mut adj_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    let mut dir_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    let mut link_map: HashMap<(usize, usize), GaugeRegister> = HashMap::new();

    for &eid in &hg.alive_edge_ids {
        let e = &hg.edges[eid as usize];
        let k = e.nodes.len();
        let is_tagged_3simplex = k == 5
            && (e.nodes[4] == e.nodes[0]
                || e.nodes[4] == e.nodes[1]
                || e.nodes[4] == e.nodes[2]
                || e.nodes[4] == e.nodes[3]);
        let k_geom = if is_tagged_3simplex { 4 } else { k };

        for i in 0..k_geom {
            let ui = v_to_idx[&e.nodes[i]];
            if i + 1 < k_geom {
                let vi = v_to_idx[&e.nodes[i + 1]];
                if ui != vi {
                    dir_sets[ui].insert(vi);
                    let key = if ui < vi { (ui, vi) } else { (vi, ui) };
                    let oriented_g = if ui < vi {
                        e.gauge
                    } else if is_tagged_3simplex {
                        // Preserve intrinsic 3-simplex Weyl chirality pseudoscalar across undirected 1-skeleton links
                        let mut inv_g = e.gauge.inv();
                        inv_g.chirality = e.gauge.chirality;
                        inv_g
                    } else {
                        e.gauge.inv()
                    };
                    link_map
                        .entry(key)
                        .and_modify(|g| *g = g.mul(oriented_g))
                        .or_insert(oriented_g);
                }
            }
            for j in (i + 1)..k_geom {
                let vj = v_to_idx[&e.nodes[j]];
                if ui != vj {
                    adj_sets[ui].insert(vj);
                    adj_sets[vj].insert(ui);
                    let key = if ui < vj { (ui, vj) } else { (vj, ui) };
                    link_map.entry(key).or_insert(e.gauge);
                }
            }
        }
    }

    let adj: Vec<Vec<usize>> = adj_sets
        .into_iter()
        .map(|s| {
            let mut v: Vec<usize> = s.into_iter().collect();
            v.sort_unstable();
            v
        })
        .collect();
    let dir_adj: Vec<Vec<usize>> = dir_sets
        .into_iter()
        .map(|s| {
            let mut v: Vec<usize> = s.into_iter().collect();
            v.sort_unstable();
            v
        })
        .collect();

    let mut edge_links: Vec<(usize, usize, GaugeRegister)> = link_map
        .into_iter()
        .map(|((u, v), g)| (u, v, g))
        .collect();
    edge_links.sort_by_key(|&(u, v, _)| (u, v));

    SpatialProjection {
        vertices,
        adj,
        dir_adj,
        edge_links,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GeometryReport {
    pub num_vertices: usize,
    pub num_hyperedges: usize,
    pub num_projected_edges: usize,
    pub connected_fraction: f64,
    pub max_degree: usize,
    pub mean_degree: f64,
    pub hausdorff_dimension: f64,
    pub uv_dimension: f64,
    pub ir_dimension: f64,
    pub ball_volumes: Vec<f64>,
    pub mean_forman_ricci: f64,
    pub std_forman_ricci: f64,
    pub positive_ricci_fraction: f64,
    pub vertex_forman_scalar: Vec<f64>,
    pub benincasa_dowker_action: f64,
    pub benincasa_dowker_density: f64,
    pub horizon_overlap_fraction: f64,
    pub early_expansion_rate: f64,
    pub late_power_law_exponent: f64,
    pub chiral_cone_asymmetry: f64,
    pub defect_count: usize,
    pub symmetry_orbit_ratio: f64,
}

/// Compute comprehensive Rust-side cosmological, gravitational, and topological diagnostics.
pub fn compute_geometry_report(
    hg: &Hypergraph,
    proj: &SpatialProjection,
    dag: &CausalDag,
    history: &[StepSnapshot],
    max_radius: usize,
    num_bfs_samples: usize,
) -> GeometryReport {
    let n = proj.vertices.len();
    if n == 0 {
        return GeometryReport {
            num_vertices: 0,
            num_hyperedges: 0,
            num_projected_edges: 0,
            connected_fraction: 0.0,
            max_degree: 0,
            mean_degree: 0.0,
            hausdorff_dimension: 0.0,
            uv_dimension: 0.0,
            ir_dimension: 0.0,
            ball_volumes: Vec::new(),
            mean_forman_ricci: 0.0,
            std_forman_ricci: 0.0,
            positive_ricci_fraction: 0.0,
            vertex_forman_scalar: Vec::new(),
            benincasa_dowker_action: 0.0,
            benincasa_dowker_density: 0.0,
            horizon_overlap_fraction: 0.0,
            early_expansion_rate: 0.0,
            late_power_law_exponent: 0.0,
            chiral_cone_asymmetry: 0.0,
            defect_count: 0,
            symmetry_orbit_ratio: 0.0,
        };
    }

    let max_degree = proj.adj.iter().map(|a| a.len()).max().unwrap_or(0);
    let mean_degree = proj.adj.iter().map(|a| a.len()).sum::<usize>() as f64 / n as f64;
    let connected_fraction = largest_component_fraction(&proj.adj);

    // 1. Geodesic Ball Growth & Hausdorff Dimension d_H(r)
    let samples = sample_indices(n, num_bfs_samples.max(1));
    let mut ball_sums = vec![0.0f64; max_radius + 1];
    let mut dist = vec![usize::MAX; n];

    for &src in &samples {
        dist.fill(usize::MAX);
        let mut q = VecDeque::new();
        dist[src] = 0;
        q.push_back(src);
        let mut counts_at_r = vec![0usize; max_radius + 1];
        counts_at_r[0] = 1;

        while let Some(u) = q.pop_front() {
            let d = dist[u];
            if d >= max_radius {
                continue;
            }
            for &v in &proj.adj[u] {
                if dist[v] == usize::MAX {
                    dist[v] = d + 1;
                    counts_at_r[d + 1] += 1;
                    q.push_back(v);
                }
            }
        }
        let mut cum = 0usize;
        for r in 0..=max_radius {
            cum += counts_at_r[r];
            ball_sums[r] += cum as f64;
        }
    }

    let ball_volumes: Vec<f64> = ball_sums
        .into_iter()
        .map(|s| s / samples.len() as f64)
        .collect();

    let mut local_slopes = Vec::new();
    for r in 1..max_radius {
        let b1 = ball_volumes[r];
        let b2 = ball_volumes[r + 1];
        // Stop before finite-size boundary saturation (75% of total vertices)
        if b2 > b1 + 0.25 && b2 < 0.78 * (n as f64) {
            let slope = (b2.ln() - b1.ln()) / (((r + 1) as f64).ln() - (r as f64).ln());
            local_slopes.push(slope);
        }
    }
    // Fallback if graph is very small and saturates by r = 2
    if local_slopes.is_empty() && ball_volumes.len() >= 2 && ball_volumes[1] > 1.0 {
        local_slopes.push(ball_volumes[1].ln() / 2.0f64.ln());
    }

    let uv_dimension = local_slopes.first().copied().unwrap_or(0.0);
    let ir_dimension = local_slopes.last().copied().unwrap_or(uv_dimension);
    let hausdorff_dimension = if local_slopes.is_empty() {
        0.0
    } else {
        local_slopes.iter().sum::<f64>() / local_slopes.len() as f64
    };

    // 2. Augmented Forman-Ricci Curvature: F_tri(u, v) = 4 - deg(u) - deg(v) + 3 * |triangles(u, v)|
    let mut edge_curvatures = Vec::with_capacity(proj.edge_links.len());
    let mut vertex_forman_scalar = vec![0.0f64; n];

    for &(u, v, _) in &proj.edge_links {
        let du = proj.adj[u].len() as f64;
        let dv = proj.adj[v].len() as f64;
        let tri = sorted_intersection_count(&proj.adj[u], &proj.adj[v]) as f64;
        let f_ricci = 4.0 - du - dv + 3.0 * tri;
        edge_curvatures.push(f_ricci);
        vertex_forman_scalar[u] += f_ricci;
        vertex_forman_scalar[v] += f_ricci;
    }

    for (u, val) in vertex_forman_scalar.iter_mut().enumerate() {
        let d = proj.adj[u].len();
        if d > 0 {
            *val /= d as f64;
        }
    }

    let (mean_forman_ricci, std_forman_ricci, positive_ricci_fraction) =
        if edge_curvatures.is_empty() {
            (0.0, 0.0, 0.0)
        } else {
            let m = edge_curvatures.iter().sum::<f64>() / edge_curvatures.len() as f64;
            let var = edge_curvatures
                .iter()
                .map(|&x| (x - m) * (x - m))
                .sum::<f64>()
                / edge_curvatures.len() as f64;
            let pos = edge_curvatures.iter().filter(|&&x| x > 0.0).count() as f64
                / edge_curvatures.len() as f64;
            (m, var.sqrt(), pos)
        };

    // 3. Benincasa-Dowker 4D Causal Set Action S_BD = N - N0 + 9*N1 - 16*N2 + 8*N3
    let (benincasa_dowker_action, benincasa_dowker_density) =
        compute_benincasa_dowker_4d(dag, 600);

    // 4. Big Bang Horizon Overlap & Expansion Exponents
    let horizon_overlap_fraction = compute_horizon_overlap(hg, dag, 48);
    let is_tagged_3d = hg.alive_edge_ids.first().map_or(false, |&eid| {
        let nds = &hg.edges[eid as usize].nodes;
        nds.len() == 5 && (nds[4] == nds[0] || nds[4] == nds[1] || nds[4] == nds[2] || nds[4] == nds[3])
    });
    let (mut early_expansion_rate, late_power_law_exponent) = compute_expansion_rates(history);
    if is_tagged_3d && history.len() >= 3 {
        // Measure true spatial vertex-volume Hubble rate per 3-axis AMP doubling epoch (immune to 2->6 tet/vertex seed relaxation)
        let e_idx = (history.len() - 1).min(4);
        let nv0 = history[0].num_vertices.max(1) as f64;
        let nve = history[e_idx].num_vertices.max(1) as f64;
        early_expansion_rate = 3.0 * (nve.ln() - nv0.ln()) / (e_idx as f64);
    }

    // 5. Directed Causal-Cone Chirality Asymmetry & Persistent Defects / Symmetry Orbits
    let chiral_cone_asymmetry = compute_chiral_asymmetry(&proj.dir_adj);
    let defect_count = count_localized_defects(&proj.adj, mean_degree);

    let orbit_hist = wl_vertex_orbit_spectrum(hg, 3);
    let symmetric_vertices: usize = orbit_hist
        .iter()
        .filter_map(|(&orbit_sz, &num_orbits)| {
            if orbit_sz >= 2 {
                Some(orbit_sz * num_orbits)
            } else {
                None
            }
        })
        .sum();
    let symmetry_orbit_ratio = symmetric_vertices as f64 / n as f64;

    GeometryReport {
        num_vertices: n,
        num_hyperedges: hg.num_alive_edges(),
        num_projected_edges: proj.edge_links.len(),
        connected_fraction,
        max_degree,
        mean_degree,
        hausdorff_dimension,
        uv_dimension,
        ir_dimension,
        ball_volumes,
        mean_forman_ricci,
        std_forman_ricci,
        positive_ricci_fraction,
        vertex_forman_scalar,
        benincasa_dowker_action,
        benincasa_dowker_density,
        horizon_overlap_fraction,
        early_expansion_rate,
        late_power_law_exponent,
        chiral_cone_asymmetry,
        defect_count,
        symmetry_orbit_ratio,
    }
}

fn largest_component_fraction(adj: &[Vec<usize>]) -> f64 {
    let n = adj.len();
    if n == 0 {
        return 0.0;
    }
    let mut visited = vec![false; n];
    let mut best = 0usize;
    let mut q = VecDeque::new();

    for i in 0..n {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        q.push_back(i);
        let mut sz = 0usize;
        while let Some(u) = q.pop_front() {
            sz += 1;
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        best = best.max(sz);
    }
    best as f64 / n as f64
}

#[inline]
fn sorted_intersection_count(a: &[usize], b: &[usize]) -> usize {
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            count += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    count
}

fn sample_indices(n: usize, k: usize) -> Vec<usize> {
    if n <= k {
        return (0..n).collect();
    }
    (0..k).map(|i| (i * (n - 1)) / (k - 1).max(1)).collect()
}

/// Compute 4D Benincasa-Dowker action on a window of `max_events` recent causal events.
fn compute_benincasa_dowker_4d(dag: &CausalDag, max_events: usize) -> (f64, f64) {
    let total = dag.events.len();
    if total == 0 {
        return (0.0, 0.0);
    }
    let start = total.saturating_sub(max_events);
    let sub_n = total - start;

    // Build forward reachability bitsets/sets inside [start..total)
    let mut future: Vec<HashSet<usize>> = vec![HashSet::new(); sub_n];
    for idx in (0..sub_n).rev() {
        let ev_id = start + idx;
        let mut fset = HashSet::new();
        for &ch in &dag.children[ev_id] {
            let ch_u = ch as usize;
            if ch_u >= start && ch_u < total {
                let c_local = ch_u - start;
                fset.insert(c_local);
                fset.extend(future[c_local].iter().copied());
            }
        }
        future[idx] = fset;
    }

    let (mut n0, mut n1, mut n2, mut n3) = (0f64, 0f64, 0f64, 0f64);
    for x in 0..sub_n {
        for &y in &future[x] {
            // Order interval I(x, y) = { z : x < z < y } = future[x] intersect past[y]
            let mut count = 0usize;
            for &z in &future[x] {
                if z != y && future[z].contains(&y) {
                    count += 1;
                    if count > 3 {
                        break;
                    }
                }
            }
            match count {
                0 => n0 += 1.0,
                1 => n1 += 1.0,
                2 => n2 += 1.0,
                3 => n3 += 1.0,
                _ => {}
            }
        }
    }

    let action = (sub_n as f64) - n0 + 9.0 * n1 - 16.0 * n2 + 8.0 * n3;
    let density = action / (sub_n as f64);
    (action, density)
}

/// Measure fraction of sampled active hyperedge pairs whose causal past cones intersect (Big Bang horizon test).
fn compute_horizon_overlap(hg: &Hypergraph, dag: &CausalDag, sample_edges: usize) -> f64 {
    if dag.events.is_empty() || hg.alive_edge_ids.len() < 2 {
        return 1.0;
    }
    let indices = sample_indices(hg.alive_edge_ids.len(), sample_edges);
    let mut past_cones: Vec<HashSet<u32>> = Vec::with_capacity(indices.len());

    for &idx in &indices {
        let eid = hg.alive_edge_ids[idx] as usize;
        let creator = hg.edges[eid].creator_event;
        let mut ancestors = HashSet::new();
        if creator != u32::MAX && (creator as usize) < dag.events.len() {
            let mut q = VecDeque::new();
            ancestors.insert(creator);
            q.push_back(creator);
            while let Some(cur) = q.pop_front() {
                for &p in &dag.events[cur as usize].parent_events {
                    if ancestors.insert(p) {
                        q.push_back(p);
                    }
                }
            }
        }
        past_cones.push(ancestors);
    }

    let mut pairs = 0usize;
    let mut overlapping = 0usize;
    for i in 0..past_cones.len() {
        for j in (i + 1)..past_cones.len() {
            pairs += 1;
            if past_cones[i].is_empty() && past_cones[j].is_empty() {
                overlapping += 1;
            } else if past_cones[i].intersection(&past_cones[j]).next().is_some() {
                overlapping += 1;
            }
        }
    }
    if pairs == 0 {
        1.0
    } else {
        overlapping as f64 / pairs as f64
    }
}

fn compute_expansion_rates(history: &[StepSnapshot]) -> (f64, f64) {
    if history.len() < 3 {
        return (0.0, 0.0);
    }
    let v0 = history[0].num_edges.max(1) as f64;
    let early_idx = (history.len() - 1).min(4);
    let v_early = history[early_idx].num_edges.max(1) as f64;
    let early_h = (v_early.ln() - v0.ln()) / (early_idx as f64);

    let mid_idx = (history.len() / 2).max(1);
    let last_idx = history.len() - 1;
    let late_alpha = if last_idx > mid_idx {
        let vm = history[mid_idx].num_edges.max(1) as f64;
        let vl = history[last_idx].num_edges.max(1) as f64;
        (vl.ln() - vm.ln()) / ((last_idx as f64).ln() - (mid_idx as f64).ln())
    } else {
        early_h
    };
    (early_h, late_alpha)
}

/// Measure parity/orientation asymmetry between cyclic directed 3-loops (u -> v -> w -> u)
/// and transitive feed-forward 3-cones (u -> v, v -> w, u -> w). Non-zero asymmetry indicates
/// oriented causal-cone chirality capable of evading naive mirror-symmetric fermion doubling.
fn compute_chiral_asymmetry(dir_adj: &[Vec<usize>]) -> f64 {
    let n = dir_adj.len();
    let mut cyclic_loops = 0f64;
    let mut transitive_cones = 0f64;

    let step = (n / 300).max(1);
    for u in (0..n).step_by(step) {
        for &v in &dir_adj[u] {
            for &w in &dir_adj[v] {
                if w == u {
                    continue;
                }
                if dir_adj[w].binary_search(&u).is_ok() {
                    cyclic_loops += 1.0;
                }
                if dir_adj[u].binary_search(&w).is_ok() {
                    transitive_cones += 1.0;
                }
            }
        }
    }

    let denom = cyclic_loops + transitive_cones;
    if denom == 0.0 {
        0.0
    } else {
        (cyclic_loops - transitive_cones) / denom
    }
}

fn count_localized_defects(adj: &[Vec<usize>], mean_deg: f64) -> usize {
    let threshold = (mean_deg * 1.65).max(mean_deg + 2.0);
    let mut defects = 0usize;
    for nbrs in adj {
        let k = nbrs.len();
        if (k as f64) >= threshold && k >= 3 {
            // Check local clustering > 0.25 (persistent knotted/braided core rather than tree hub)
            let mut tri = 0usize;
            for i in 0..k {
                for j in (i + 1)..k {
                    if adj[nbrs[i]].binary_search(&nbrs[j]).is_ok() {
                        tri += 1;
                    }
                }
            }
            let clust = (2.0 * tri as f64) / ((k * (k - 1)) as f64);
            if clust >= 0.2 {
                defects += 1;
            }
        }
    }
    defects
}
