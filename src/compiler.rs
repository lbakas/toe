use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::model::{GaugeRegister, Hypergraph};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompileDownReport {
    pub original_vertices: usize,
    pub original_edges: usize,
    pub compiled_pure_vertices: usize,
    pub compiled_pure_edges: usize,
    pub exact_roundtrip_match: bool,
    pub relabeled_invariance_match: bool,
}

/// Compile a gauge-decorated `Hypergraph` into a **100% pure unlabeled ordered `Hypergraph`** (`decorated = false`)
/// by replacing each `GaugeRegister` `(u1, su2, su3, chirality)` with vertex-relabeling-invariant topological
/// sub-hypergraph gadgets attached to an auxiliary mediator vertex `m_e`:
///
/// - Spine hyperedge `(v_0, ..., v_{k-1})` -> arity >= 5 tagged spine `(m_e, m_e, m_e, v_0, ..., v_{k-1})`
/// - Chirality (-1 / +1) -> binary loop motifs `(m_e, c)` + `(c, c)` (1 for -1, 2 for +1)
/// - `U(1)_Y` phase `u1` (0..11) -> `u1` pendant binary hairs `(m_e, p_i)`
/// - `SU(2)_L` quaternion `su2` (0..7) -> `su2` arity-3 petals `(m_e, s_i, s_i)`
/// - `SU(3)_C` Heisenberg `su3` = `9*a + 3*b + c` -> arity-4 triality petals:
///     * `a` copies of `(m_e, x, x, x)`
///     * `b` copies of `(m_e, m_e, y, y)`
///     * `c` copies of `(m_e, z, m_e, z)`
pub fn compile_decorated_to_pure(hg: &Hypergraph) -> Hypergraph {
    let mut pure = Hypergraph::new(false);
    pure.step = hg.step;

    for &v in &hg.active_vertices() {
        pure.ensure_vertex(v);
    }

    for &eid in &hg.alive_edge_ids {
        let e = &hg.edges[eid as usize];
        let m = pure.alloc_vertex();

        // 1. Spine edge with unmistakable triple-mediator prefix `(m, m, m, v_0, ..., v_{k-1})` (arity >= 4)
        let mut spine = Vec::with_capacity(3 + e.nodes.len());
        spine.extend_from_slice(&[m, m, m]);
        spine.extend_from_slice(&e.nodes);
        pure.add_edge(spine, GaugeRegister::identity(), e.birth_step, u32::MAX);

        let g = e.gauge;

        // 2. Chirality gadget: binary link `(m, c)` where `c` carries a self-loop `(c, c)`
        let chiral_loops = match g.chirality {
            -1 => 1,
            1 => 2,
            _ => 0,
        };
        for _ in 0..chiral_loops {
            let c = pure.alloc_vertex();
            pure.add_edge(vec![m, c], GaugeRegister::identity(), e.birth_step, u32::MAX);
            pure.add_edge(vec![c, c], GaugeRegister::identity(), e.birth_step, u32::MAX);
        }

        // 3. U(1)_Y phase gadget: `u1` pendant binary hairs `(m, p)` where `p` has no self-loop
        for _ in 0..(g.u1 % 12) {
            let p = pure.alloc_vertex();
            pure.add_edge(vec![m, p], GaugeRegister::identity(), e.birth_step, u32::MAX);
        }

        // 4. SU(2)_L quaternion gadget: `su2` arity-3 petals `(m, s, s)`
        for _ in 0..(g.su2 % 8) {
            let s = pure.alloc_vertex();
            pure.add_edge(vec![m, s, s], GaugeRegister::identity(), e.birth_step, u32::MAX);
        }

        // 5. SU(3)_C color triality gadget: `(a, b, c)` in Z_3^3 encoded as non-isomorphic arity-4 petals
        let su3 = g.su3 % 27;
        let a = (su3 / 9) % 3;
        let b = (su3 / 3) % 3;
        let c = su3 % 3;

        for _ in 0..a {
            let x = pure.alloc_vertex();
            pure.add_edge(vec![m, x, x, x], GaugeRegister::identity(), e.birth_step, u32::MAX);
        }
        for _ in 0..b {
            let y = pure.alloc_vertex();
            pure.add_edge(vec![m, m, y, y], GaugeRegister::identity(), e.birth_step, u32::MAX);
        }
        for _ in 0..c {
            let z = pure.alloc_vertex();
            pure.add_edge(vec![m, z, m, z], GaugeRegister::identity(), e.birth_step, u32::MAX);
        }
    }

    pure
}

/// Decompile a pure unlabeled hypergraph back into a gauge-decorated `Hypergraph` purely by inspecting
/// unlabeled sub-hypergraph topology! Works even if all vertex IDs have been arbitrarily permuted.
pub fn decompile_pure_to_decorated(pure: &Hypergraph) -> Hypergraph {
    let mut self_loop_verts: HashSet<u32> = HashSet::new();
    for &eid in &pure.alive_edge_ids {
        let nodes = &pure.edges[eid as usize].nodes;
        if nodes.len() == 2 && nodes[0] == nodes[1] {
            self_loop_verts.insert(nodes[0]);
        }
    }

    // Identify mediator vertices `m` from triple-prefix spine hyperedges `(m, m, m, v_0, ...)`
    // Note: arity-4 petals `(m, m, y, y)` have `nodes[0] == nodes[1]` ONLY, NOT `nodes[0] == nodes[1] == nodes[2]`
    // unless `y == m` (never generated since `y` is freshly allocated).
    let mut spines: Vec<(u32, Vec<u32>, u32)> = Vec::new();
    let mut mediators: HashSet<u32> = HashSet::new();

    for &eid in &pure.alive_edge_ids {
        let e = &pure.edges[eid as usize];
        if e.nodes.len() >= 4 && e.nodes[0] == e.nodes[1] && e.nodes[1] == e.nodes[2] {
            let m = e.nodes[0];
            mediators.insert(m);
            spines.push((m, e.nodes[3..].to_vec(), e.birth_step));
        }
    }

    // Accumulate topological motif counts per mediator `m`
    let mut u1_counts: HashMap<u32, u8> = HashMap::new();
    let mut chiral_counts: HashMap<u32, u8> = HashMap::new();
    let mut su2_counts: HashMap<u32, u8> = HashMap::new();
    let mut su3_a: HashMap<u32, u8> = HashMap::new();
    let mut su3_b: HashMap<u32, u8> = HashMap::new();
    let mut su3_c: HashMap<u32, u8> = HashMap::new();

    for &eid in &pure.alive_edge_ids {
        let nodes = &pure.edges[eid as usize].nodes;
        let m = nodes[0];
        if !mediators.contains(&m) {
            continue;
        }
        match nodes.len() {
            2 if nodes[0] != nodes[1] => {
                if self_loop_verts.contains(&nodes[1]) {
                    *chiral_counts.entry(m).or_insert(0) += 1;
                } else {
                    *u1_counts.entry(m).or_insert(0) += 1;
                }
            }
            3 if nodes[1] == nodes[2] && nodes[0] != nodes[1] => {
                *su2_counts.entry(m).or_insert(0) += 1;
            }
            4 => {
                // Distinguish the 3 SU(3) triality petals vs. 1-node spine `(m, m, m, v_0)`:
                if nodes[0] == nodes[1] && nodes[1] == nodes[2] {
                    // Spine edge of unary hyperedge `(v_0)`, already handled
                } else if nodes[1] == nodes[2] && nodes[2] == nodes[3] && nodes[0] != nodes[1] {
                    *su3_a.entry(m).or_insert(0) += 1;
                } else if nodes[0] == nodes[1] && nodes[2] == nodes[3] && nodes[0] != nodes[2] {
                    *su3_b.entry(m).or_insert(0) += 1;
                } else if nodes[0] == nodes[2] && nodes[1] == nodes[3] && nodes[0] != nodes[1] {
                    *su3_c.entry(m).or_insert(0) += 1;
                }
            }
            _ => {}
        }
    }

    let mut recovered = Hypergraph::new(true);
    recovered.step = pure.step;

    for (m, orig_nodes, birth) in spines {
        let u1 = u1_counts.get(&m).copied().unwrap_or(0) % 12;
        let su2 = su2_counts.get(&m).copied().unwrap_or(0) % 8;
        let a = su3_a.get(&m).copied().unwrap_or(0) % 3;
        let b = su3_b.get(&m).copied().unwrap_or(0) % 3;
        let c = su3_c.get(&m).copied().unwrap_or(0) % 3;
        let su3 = 9 * a + 3 * b + c;
        let chirality = match chiral_counts.get(&m).copied().unwrap_or(0) {
            1 => -1,
            2 => 1,
            _ => 0,
        };

        recovered.add_edge(
            orig_nodes,
            GaugeRegister::new(u1, su2, su3, chirality),
            birth,
            u32::MAX,
        );
    }

    recovered
}

/// Permute all vertex IDs of a hypergraph deterministically to verify pure topological relabeling invariance.
pub fn scramble_vertex_ids(hg: &Hypergraph) -> Hypergraph {
    let verts = hg.active_vertices();
    let n = verts.len();
    let mut perm_map = HashMap::with_capacity(n);
    for (i, &v) in verts.iter().enumerate() {
        // Bijective affine permutation modulo n (since gcd(7, 1) or simple reversal + offset is bijective)
        let mapped = ((n - 1 - i) + 1000) as u32;
        perm_map.insert(v, mapped);
    }

    let mut out = Hypergraph::new(hg.decorated);
    out.step = hg.step;
    for &eid in &hg.alive_edge_ids {
        let e = &hg.edges[eid as usize];
        let mapped_nodes: Vec<u32> = e.nodes.iter().map(|v| perm_map[v]).collect();
        out.add_edge(mapped_nodes, e.gauge, e.birth_step, u32::MAX);
    }
    out
}
