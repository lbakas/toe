use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::engine::step_foliation;
use crate::model::{GaugeRegister, Hypergraph, RewriteRule};

/// Exact discrete exterior calculus 2-complex `(V, E_1, F_2)` extracted from an arbitrary `Hypergraph`.
///
/// Guarantees the exact topological identity `B_1 * B_2 == 0` (boundary of a boundary is zero)
/// on *any* curved, flat, regular, or irregular hypergraph so closed string-net excitations strictly
/// obey discrete Gauss's law (`div E == 0`) with zero longitudinal polarization leakage.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hypergraph2Complex {
    pub num_vertices: usize,
    pub num_edges_1d: usize,
    pub num_plaquettes_2d: usize,
    /// Canonical undirected 1-edges `(u_idx, v_idx)` with `u_idx < v_idx`
    pub edges_1d: Vec<(usize, usize)>,
    /// Sparse coboundary/boundary entries for each plaquette `p`: list of `(edge_1d_idx, sign in {-1, +1})`
    pub plaquettes: Vec<Vec<(usize, i8)>>,
    /// BFS geodesic hop distance of every vertex from `source_vertex`
    pub vertex_dist: Vec<u32>,
    /// Midpoint geodesic distance of every 1-edge from `source_vertex`
    pub edge_dist: Vec<f32>,
    /// Centroid vertex index in `0..num_vertices`
    pub source_vertex: usize,
    /// Up to 3 linearly independent elementary closed plaquette loops incident to `source_vertex`
    pub source_seed_loops: Vec<Vec<(usize, i8)>>,
    /// Optional 3D topological coordinates `(x, y, z)` for visualization & exact k-space checks
    pub coords_3d: Option<Vec<[f32; 3]>>,
}

/// Grow a 3D or 2D closed-loop string-net condensate hypergraph by generational causal shell expansion
/// from a single origin seed cell `(0, 0, 0)` up to linear box diameter `box_l`.
///
/// Each hyperedge is an ordered 4-tuple `(v0, v1, v2, v3)` representing an elementary closed string plaquette.
pub fn build_string_net_vacuum(box_l: usize, spatial_dim: usize, periodic: bool) -> (Hypergraph, Vec<[f32; 3]>) {
    let lx = box_l.max(4);
    let ly = box_l.max(4);
    let lz = if spatial_dim >= 3 { box_l.max(4) } else { 1 };

    let mut hg = Hypergraph::new(false);
    let total_v = lx * ly * lz;
    let mut coords = vec![[0.0f32; 3]; total_v];

    let vid = |x: usize, y: usize, z: usize| -> u32 {
        ((x * ly + y) * lz + z) as u32
    };

    let cx = (lx as f32 - 1.0) * 0.5;
    let cy = (ly as f32 - 1.0) * 0.5;
    let cz = (lz as f32 - 1.0) * 0.5;

    for x in 0..lx {
        for y in 0..ly {
            for z in 0..lz {
                let id = vid(x, y, z);
                hg.ensure_vertex(id);
                coords[id as usize] = [x as f32 - cx, y as f32 - cy, z as f32 - cz];
            }
        }
    }

    let x_lim = if periodic { lx } else { lx - 1 };
    let y_lim = if periodic { ly } else { ly - 1 };
    let z_lim = if spatial_dim >= 3 {
        if periodic { lz } else { lz - 1 }
    } else {
        0
    };

    // Assign birth_step by Manhattan causal shell distance from origin seed `(lx/2, ly/2, lz/2)`
    // so the hypergraph encodes radial Big Bang / string-net causal shell condensation!
    let ox = lx / 2;
    let oy = ly / 2;
    let oz = lz / 2;

    for x in 0..lx {
        for y in 0..ly {
            for z in 0..lz {
                let shell = x.abs_diff(ox) + y.abs_diff(oy) + z.abs_diff(oz);
                let xn = (x + 1) % lx;
                let yn = (y + 1) % ly;
                let zn = if lz > 1 { (z + 1) % lz } else { 0 };

                // XY closed-loop plaquette
                if x < x_lim && y < y_lim {
                    hg.add_edge(
                        vec![vid(x, y, z), vid(xn, y, z), vid(xn, yn, z), vid(x, yn, z)],
                        GaugeRegister::identity(),
                        shell as u32,
                        u32::MAX,
                    );
                }
                if spatial_dim >= 3 {
                    // YZ closed-loop plaquette
                    if y < y_lim && z < z_lim {
                        hg.add_edge(
                            vec![vid(x, y, z), vid(x, yn, z), vid(x, yn, zn), vid(x, y, zn)],
                            GaugeRegister::identity(),
                            shell as u32,
                            u32::MAX,
                        );
                    }
                    // ZX closed-loop plaquette
                    if z < z_lim && x < x_lim {
                        hg.add_edge(
                            vec![vid(x, y, z), vid(x, y, zn), vid(xn, y, zn), vid(xn, y, z)],
                            GaugeRegister::identity(),
                            shell as u32,
                            u32::MAX,
                        );
                    }
                }
            }
        }
    }

    hg.step = (ox + oy + oz) as u32;
    (hg, coords)
}

/// Extract the exact oriented 2-complex `(V, E_1, F_2)` from any `Hypergraph`.
/// Works seamlessly on both 3-ary simplicial rules (`big_bang_sm_3d`, `gorard_pure_gravity`, etc.)
/// and 4-ary string-net loop rules (`string_net_3d_vacuum`, `string_net_2d_sheet`).
pub fn extract_hypergraph_2complex(
    hg: &Hypergraph,
    coords_override: Option<Vec<[f32; 3]>>,
) -> Hypergraph2Complex {
    let active_verts = hg.active_vertices();
    let n = active_verts.len();
    if n == 0 {
        return Hypergraph2Complex {
            num_vertices: 0,
            num_edges_1d: 0,
            num_plaquettes_2d: 0,
            edges_1d: Vec::new(),
            plaquettes: Vec::new(),
            vertex_dist: Vec::new(),
            edge_dist: Vec::new(),
            source_vertex: 0,
            source_seed_loops: Vec::new(),
            coords_3d: None,
        };
    }

    let mut v_to_idx = HashMap::with_capacity(n);
    for (idx, &v) in active_verts.iter().enumerate() {
        v_to_idx.insert(v, idx);
    }

    let mut edge_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut edges_1d: Vec<(usize, usize)> = Vec::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut plaquettes: Vec<Vec<(usize, i8)>> = Vec::new();
    let mut seen_plaq_signatures: HashSet<Vec<(usize, i8)>> = HashSet::new();

    let mut get_or_insert_edge = |a: usize, b: usize| -> (usize, i8) {
        let (key, sign) = if a < b { ((a, b), 1i8) } else { ((b, a), -1i8) };
        if let Some(&eidx) = edge_map.get(&key) {
            (eidx, sign)
        } else {
            let eidx = edges_1d.len();
            edges_1d.push(key);
            edge_map.insert(key, eidx);
            adj[key.0].push(key.1);
            adj[key.1].push(key.0);
            (eidx, sign)
        }
    };

    for &eid in &hg.alive_edge_ids {
        let raw_nodes = &hg.edges[eid as usize].nodes;
        if raw_nodes.len() < 3 {
            if raw_nodes.len() == 2 && raw_nodes[0] != raw_nodes[1] {
                let u = v_to_idx[&raw_nodes[0]];
                let v = v_to_idx[&raw_nodes[1]];
                let _ = get_or_insert_edge(u, v);
            }
            continue;
        }

        // 5-ary tagged 3-simplex `(v0, v1, v2, v3, v_tag)` (3D smooth simplicial manifold):
        // extract all 4 oriented boundary triangles `(v0,v1,v2), (v0,v2,v3), (v0,v3,v1), (v1,v3,v2)`!
        if raw_nodes.len() == 5 {
            let u0 = v_to_idx[&raw_nodes[0]];
            let u1 = v_to_idx[&raw_nodes[1]];
            let u2 = v_to_idx[&raw_nodes[2]];
            let u3 = v_to_idx[&raw_nodes[3]];
            let utag = v_to_idx[&raw_nodes[4]];
            if u0 != u1
                && u0 != u2
                && u0 != u3
                && u1 != u2
                && u1 != u3
                && u2 != u3
                && (utag == u0 || utag == u1 || utag == u2 || utag == u3)
            {
                let tet_faces = [
                    [u0, u1, u2],
                    [u0, u2, u3],
                    [u0, u3, u1],
                    [u1, u3, u2],
                ];
                for tri in tet_faces {
                    let mut boundary = vec![
                        get_or_insert_edge(tri[0], tri[1]),
                        get_or_insert_edge(tri[1], tri[2]),
                        get_or_insert_edge(tri[2], tri[0]),
                    ];
                    boundary.sort_by_key(|&(eidx, _)| eidx);
                    let neg_b: Vec<(usize, i8)> = boundary.iter().map(|&(e, s)| (e, -s)).collect();
                    if !seen_plaq_signatures.contains(&boundary) && !seen_plaq_signatures.contains(&neg_b) {
                        seen_plaq_signatures.insert(boundary.clone());
                        plaquettes.push(boundary);
                    }
                }
                continue;
            }
        }

        // Map to dense vertex indices and check that consecutive vertices around the closed cycle are distinct
        let cycle: Vec<usize> = raw_nodes.iter().map(|v| v_to_idx[v]).collect();
        let k = cycle.len();
        let mut boundary: Vec<(usize, i8)> = Vec::with_capacity(k);
        let mut valid_cycle = true;

        for i in 0..k {
            let a = cycle[i];
            let b = cycle[(i + 1) % k];
            if a == b {
                valid_cycle = false;
                break;
            }
            boundary.push(get_or_insert_edge(a, b));
        }

        if !valid_cycle {
            continue;
        }

        // Combine any duplicate edges inside a degenerate cycle; skip if boundary cancels completely
        let mut combined: HashMap<usize, i8> = HashMap::with_capacity(k);
        for (eidx, sgn) in boundary {
            let entry = combined.entry(eidx).or_insert(0);
            *entry += sgn;
        }
        let mut cleaned: Vec<(usize, i8)> = combined
            .into_iter()
            .filter(|&(_, s)| s != 0)
            .collect();
        if cleaned.len() < 3 {
            continue;
        }
        cleaned.sort_by_key(|&(eidx, _)| eidx);

        // Deduplicate identical or opposite-orientation plaquettes
        let mut neg_cleaned: Vec<(usize, i8)> = cleaned.iter().map(|&(e, s)| (e, -s)).collect();
        neg_cleaned.sort_by_key(|&(eidx, _)| eidx);
        if !seen_plaq_signatures.contains(&cleaned) && !seen_plaq_signatures.contains(&neg_cleaned) {
            seen_plaq_signatures.insert(cleaned.clone());
            plaquettes.push(cleaned);
        }
    }

    // Choose centroid `source_vertex`: if coords_override is provided, pick vertex closest to (0,0,0);
    // otherwise pick vertex minimizing max BFS eccentricity over a sample of landmarks.
    let source_vertex = if let Some(ref c) = coords_override {
        c.iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
                let db = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
                da.partial_cmp(&db).unwrap()
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    } else {
        find_graph_centroid(&adj)
    };

    // Full BFS from `source_vertex`
    let vertex_dist = bfs_distances(&adj, source_vertex);
    let edge_dist: Vec<f32> = edges_1d
        .iter()
        .map(|&(u, v)| {
            let du = vertex_dist[u];
            let dv = vertex_dist[v];
            if du == u32::MAX || dv == u32::MAX {
                f32::INFINITY
            } else {
                0.5 * (du as f32 + dv as f32)
            }
        })
        .collect();

    // Collect linearly/edge-diverse elementary closed plaquette loops incident to `source_vertex` (or distance <= 1)
    let mut source_seed_loops: Vec<Vec<(usize, i8)>> = Vec::new();
    let mut used_edges: HashSet<usize> = HashSet::new();

    for p in &plaquettes {
        let touches_source = p.iter().any(|&(eidx, _)| {
            let (u, v) = edges_1d[eidx];
            u == source_vertex || v == source_vertex
        });
        if touches_source {
            // Prefer plaquettes introducing at least 2 new edges (orthogonal planes!)
            let new_e = p.iter().filter(|&&(eidx, _)| !used_edges.contains(&eidx)).count();
            if new_e >= 2 {
                for &(eidx, _) in p {
                    used_edges.insert(eidx);
                }
                source_seed_loops.push(p.clone());
                if source_seed_loops.len() >= 3 {
                    break;
                }
            }
        }
    }
    if source_seed_loops.is_empty() && !plaquettes.is_empty() {
        source_seed_loops.push(plaquettes[0].clone());
    }

    Hypergraph2Complex {
        num_vertices: n,
        num_edges_1d: edges_1d.len(),
        num_plaquettes_2d: plaquettes.len(),
        edges_1d,
        plaquettes,
        vertex_dist,
        edge_dist,
        source_vertex,
        source_seed_loops,
        coords_3d: coords_override,
    }
}

fn bfs_distances(adj: &[Vec<usize>], src: usize) -> Vec<u32> {
    let mut dist = vec![u32::MAX; adj.len()];
    let mut q = VecDeque::new();
    dist[src] = 0;
    q.push_back(src);
    while let Some(u) = q.pop_front() {
        let d = dist[u];
        for &v in &adj[u] {
            if dist[v] == u32::MAX {
                dist[v] = d + 1;
                q.push_back(v);
            }
        }
    }
    dist
}

fn find_graph_centroid(adj: &[Vec<usize>]) -> usize {
    let n = adj.len();
    if n <= 1 {
        return 0;
    }
    let k = 16.min(n);
    let landmarks: Vec<usize> = (0..k).map(|i| (i * (n - 1)) / (k - 1).max(1)).collect();
    let mut max_ecc = vec![0u32; n];

    for &lm in &landmarks {
        let d = bfs_distances(adj, lm);
        for i in 0..n {
            max_ecc[i] = max_ecc[i].max(d[i]);
        }
    }

    max_ecc
        .into_iter()
        .enumerate()
        .min_by_key(|&(_, ecc)| ecc)
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscretePumpProbeResult {
    pub steps_tracked: usize,
    pub wavefront_radii: Vec<f64>,
    pub diff_edge_counts: Vec<usize>,
    pub causal_cone_speed: f64,
}

/// Pure discrete topological two-copy pump-probe experiment:
/// Clones `hg`, applies a localized orientation/reconnection flip on one central hyperedge in `hg_pert`,
/// evolves `hg_vac` and `hg_pert` in lockstep, and tracks how the symmetric difference `H_pert (-) H_vac`
/// expands in geodesic distance `r(t)` from the perturbation origin.
pub fn run_discrete_pump_probe(
    hg: &Hypergraph,
    rule: &RewriteRule,
    probe_steps: usize,
    max_events_per_step: usize,
) -> DiscretePumpProbeResult {
    let cpx = extract_hypergraph_2complex(hg, None);
    if cpx.num_vertices == 0 || hg.alive_edge_ids.is_empty() {
        return DiscretePumpProbeResult {
            steps_tracked: 0,
            wavefront_radii: Vec::new(),
            diff_edge_counts: Vec::new(),
            causal_cone_speed: 0.0,
        };
    }

    let active_verts = hg.active_vertices();
    let center_vid = active_verts[cpx.source_vertex];

    // Map original vertex IDs -> initial geodesic distance from `center_vid`
    let mut base_dist: HashMap<u32, u32> = HashMap::with_capacity(active_verts.len());
    for (idx, &v) in active_verts.iter().enumerate() {
        base_dist.insert(v, cpx.vertex_dist[idx]);
    }

    let mut hg_vac = hg.clone();
    let mut hg_pert = hg.clone();

    // Inject a localized topological loop-orientation twist on one central hyperedge in `hg_pert`
    if let Some(&target_eid) = hg_pert
        .vertex_adj
        .get(center_vid as usize)
        .and_then(|list| list.first())
    {
        hg_pert.edges[target_eid as usize].nodes.reverse();
    }

    let mut wavefront_radii = Vec::with_capacity(probe_steps);
    let mut diff_edge_counts = Vec::with_capacity(probe_steps);

    for _ in 0..probe_steps {
        step_foliation(&mut hg_vac, rule, None, max_events_per_step, false);
        step_foliation(&mut hg_pert, rule, None, max_events_per_step, false);

        // Extend vertex distances to newly spawned vertices using neighbor average + 1
        for graph in [&hg_vac, &hg_pert] {
            for &eid in &graph.alive_edge_ids {
                let nodes = &graph.edges[eid as usize].nodes;
                let known_min = nodes
                    .iter()
                    .filter_map(|v| base_dist.get(v).copied())
                    .filter(|&d| d != u32::MAX)
                    .min();
                if let Some(km) = known_min {
                    for &v in nodes {
                        base_dist.entry(v).or_insert(km);
                    }
                }
            }
        }

        let vac_set: HashSet<Vec<u32>> = hg_vac
            .alive_edge_ids
            .iter()
            .map(|&eid| hg_vac.edges[eid as usize].nodes.clone())
            .collect();
        let pert_set: HashSet<Vec<u32>> = hg_pert
            .alive_edge_ids
            .iter()
            .map(|&eid| hg_pert.edges[eid as usize].nodes.clone())
            .collect();

        let mut radii = Vec::new();
        for edge_tuple in vac_set.symmetric_difference(&pert_set) {
            if let Some(r) = edge_tuple
                .iter()
                .filter_map(|v| base_dist.get(v).copied())
                .filter(|&d| d != u32::MAX)
                .max()
            {
                radii.push(r as f64);
            }
        }

        diff_edge_counts.push(radii.len());
        let front_r = if radii.is_empty() {
            0.0
        } else {
            radii.sort_by(|a, b| a.partial_cmp(b).unwrap());
            // 90th percentile causal wavefront radius
            radii[((radii.len() - 1) * 9) / 10]
        };
        wavefront_radii.push(front_r);
    }

    let speed = if wavefront_radii.len() >= 2 {
        (wavefront_radii.last().copied().unwrap_or(0.0) - wavefront_radii[0])
            / ((wavefront_radii.len() - 1) as f64)
    } else {
        0.0
    };

    DiscretePumpProbeResult {
        steps_tracked: probe_steps,
        wavefront_radii,
        diff_edge_counts,
        causal_cone_speed: speed.max(0.0),
    }
}
