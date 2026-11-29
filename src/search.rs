use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::engine::{
    step_foliation_boosted, step_foliation_regulated, step_stellar_3d, step_stellar_3d_boosted,
    CausalDag, EvolutionResult, StepSnapshot,
};
use crate::geometry::{build_spatial_projection, compute_geometry_report};
use crate::model::{GaugeCouplingMode, GaugeRegister, Hypergraph, RewriteRule};
use crate::multiway::analyze_multiway;
use crate::photon::extract_hypergraph_2complex;

/// Fast deterministic SplitMix64 PRNG (zero external crate overhead, reproducible across threads).
#[derive(Clone, Copy, Debug)]
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn usize_below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    #[inline]
    fn u32_below(&mut self, bound: u32) -> u32 {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as u32) % bound
        }
    }

    #[inline]
    fn chance(&mut self, num: u32, den: u32) -> bool {
        self.u32_below(den) < num
    }
}

/// Evolvable Universe Genome combining:
/// 1. Minimal Big Bang `seed_edges`
/// 2. Cosmological expansion rule `grow_lhs -> grow_rhs`
/// 3. Optional reversible topological annealing/reconnection rule `anneal_lhs -> anneal_rhs`
///    (volume-preserving 2->2 or 3->3 Pachner-like smoothing moves that cool curvature noise!)
fn default_one() -> u32 {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuleGenome {
    pub id: String,
    pub generation: u32,
    pub lineage: String,
    pub arity: usize,
    pub seed_edges: Vec<Vec<u32>>,
    pub grow_lhs: Vec<Vec<u32>>,
    pub grow_rhs: Vec<Vec<u32>>,
    pub anneal_lhs: Option<Vec<Vec<u32>>>,
    pub anneal_rhs: Option<Vec<Vec<u32>>>,
    pub anneal_every: u32,
    #[serde(default = "default_one")]
    pub anneal_passes: u32,
    #[serde(default)]
    pub post_cool_sweeps: u32,
    #[serde(default)]
    pub valence_cap: u32,
    #[serde(default)]
    pub ricci_anneal: bool,
    #[serde(default)]
    pub stellar_3d: bool,
    #[serde(default)]
    pub braid_variant: u32,
    pub coupling: String,
}

impl RuleGenome {
    pub fn genome_hash_hex(&self) -> String {
        let mut h = blake3::Hasher::new();
        h.update(self.coupling.as_bytes());
        h.update(&(self.arity as u32).to_le_bytes());
        h.update(&self.valence_cap.to_le_bytes());
        h.update(&[self.ricci_anneal as u8, self.stellar_3d as u8]);
        if self.stellar_3d {
            h.update(&self.braid_variant.to_le_bytes());
        }
        hash_edge_vec(&mut h, &self.seed_edges, 10);
        hash_edge_vec(&mut h, &self.grow_lhs, 20);
        hash_edge_vec(&mut h, &self.grow_rhs, 30);
        if let (Some(ref al), Some(ref ar)) = (&self.anneal_lhs, &self.anneal_rhs) {
            h.update(&self.anneal_every.to_le_bytes());
            h.update(&self.anneal_passes.to_le_bytes());
            h.update(&self.post_cool_sweeps.to_le_bytes());
            hash_edge_vec(&mut h, al, 40);
            hash_edge_vec(&mut h, ar, 50);
        }
        let b = h.finalize();
        let mut arr = [0u8; 16];
        arr.copy_from_slice(&b.as_bytes()[..16]);
        format!("{:032x}", u128::from_le_bytes(arr))
    }

    pub fn coupling_mode(&self) -> GaugeCouplingMode {
        match self.coupling.as_str() {
            "pure" => GaugeCouplingMode::PureTopological,
            "ym" => GaugeCouplingMode::ConservativeYangMills,
            _ => GaugeCouplingMode::ChiralElectroweakStrong,
        }
    }
}

fn hash_edge_vec(h: &mut blake3::Hasher, edges: &[Vec<u32>], tag: u8) {
    h.update(&[tag]);
    h.update(&(edges.len() as u32).to_le_bytes());
    for e in edges {
        h.update(&(e.len() as u32).to_le_bytes());
        for &v in e {
            h.update(&v.to_le_bytes());
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct MutationPolicy {
    /// Percentage [0..100] of offspring bred from elites vs fresh immigrants
    pub elite_breed_pct: u32,
    /// Percentage [0..100] of elite offspring using two-parent crossover
    pub crossover_pct: u32,
    /// Percentage [0..100] of fresh immigrants using 4-ary string-net loops vs 3-ary simplices
    pub string_net_4ary_pct: u32,
    /// Percentage [0..100] probability of attaching/enabling a reversible 2->2 annealing rule
    pub anneal_attach_pct: u32,
    /// Percentage [0..100] bias toward chirality/slot-twist mutations (boosts Quantum Bell & Chiral SM)
    pub twist_mutation_pct: u32,
    /// Enforce strict hub-free locality (`max_degree <= 32` & large geodesic radius, using degree-conserving fission!)
    #[serde(default)]
    pub enforce_strict_locality: bool,
}

impl Default for MutationPolicy {
    fn default() -> Self {
        Self {
            elite_breed_pct: 58,
            crossover_pct: 38,
            string_net_4ary_pct: 40,
            anneal_attach_pct: 75,
            twist_mutation_pct: 30,
            enforce_strict_locality: false,
        }
    }
}

/// Generate a batch of diverse candidate `RuleGenome`s via adaptive `MutationPolicy`.
pub fn generate_next_population(
    elites: &[RuleGenome],
    batch_size: usize,
    generation: u32,
    seed: u64,
    policy: MutationPolicy,
) -> Vec<RuleGenome> {
    let mut rng = Rng64::new(seed ^ ((generation as u64).wrapping_mul(0x517C_C1B7_2722_0A95)));
    let mut pop = Vec::with_capacity(batch_size);

    for idx in 0..batch_size {
        let mut g = if !elites.is_empty() && rng.chance(policy.elite_breed_pct, 100) {
            let p1 = &elites[rng.usize_below(elites.len())];
            if elites.len() >= 2 && rng.chance(policy.crossover_pct, 100) {
                let p2 = &elites[rng.usize_below(elites.len())];
                crossover_and_mutate(p1, p2, generation, idx, policy, &mut rng)
            } else {
                mutate_genome_with_policy(p1, generation, idx, policy, &mut rng)
            }
        } else if policy.enforce_strict_locality && rng.chance(82, 100) {
            random_local_fission_genome(generation, idx, &mut rng)
        } else if rng.chance(policy.string_net_4ary_pct, 100) {
            random_string_net_4ary_genome(generation, idx, &mut rng)
        } else {
            random_simplicial_3ary_genome(generation, idx, &mut rng)
        };

        // Enforce adaptive annealing attachment rate if missing
        if g.anneal_lhs.is_none() && rng.chance(policy.anneal_attach_pct, 100) {
            if g.arity == 3 {
                g.anneal_lhs = Some(vec![vec![0, 1, 2], vec![1, 0, 3]]);
                g.anneal_rhs = Some(match rng.usize_below(3) {
                    0 => vec![vec![3, 1, 0], vec![1, 3, 2]],
                    1 => vec![vec![2, 3, 0], vec![3, 2, 1]],
                    _ => vec![vec![0, 3, 1], vec![1, 3, 2]],
                });
            } else if g.arity == 4 {
                g.anneal_lhs = Some(vec![vec![0, 1, 2, 3], vec![1, 2, 4, 5]]);
                g.anneal_rhs = Some(vec![vec![0, 1, 4, 3], vec![1, 2, 5, 4]]);
            }
        }
        pop.push(g);
    }

    pop
}

/// Partition a flat pool of vertex tokens into `num_edges` k-ary hyperedges without duplicate vertices inside
/// a single hyperedge whenever possible, preserving exact vertex multiplicities (`Delta deg(v_old) <= 0`)!
fn partition_tokens_into_distinct_tuples(
    mut tokens: Vec<u32>,
    arity: usize,
    rng: &mut Rng64,
) -> Vec<Vec<u32>> {
    // Fisher-Yates shuffle
    for i in (1..tokens.len()).rev() {
        let j = rng.usize_below(i + 1);
        tokens.swap(i, j);
    }
    let mut edges: Vec<Vec<u32>> = tokens.chunks(arity).map(|c| c.to_vec()).collect();
    let m = edges.len();
    // Repair any duplicate vertex inside the same k-tuple via cross-tuple token swaps
    for _pass in 0..16 {
        let mut clean = true;
        for ei in 0..m {
            let mut dup_slot = None;
            for a in 0..arity {
                for b in (a + 1)..arity {
                    if edges[ei][a] == edges[ei][b] {
                        dup_slot = Some(b);
                        break;
                    }
                }
                if dup_slot.is_some() {
                    break;
                }
            }
            if let Some(sb) = dup_slot {
                clean = false;
                let bad_v = edges[ei][sb];
                let start_ej = rng.usize_below(m);
                let mut swapped = false;
                for off in 1..m {
                    let ej = (start_ej + off) % m;
                    for sj in 0..arity {
                        let cand_v = edges[ej][sj];
                        if cand_v != bad_v
                            && !edges[ei].contains(&cand_v)
                            && edges[ej].iter().filter(|&&x| x == bad_v).count() == 0
                        {
                            edges[ei][sb] = cand_v;
                            edges[ej][sj] = bad_v;
                            swapped = true;
                            break;
                        }
                    }
                    if swapped {
                        break;
                    }
                }
            }
        }
        if clean {
            break;
        }
    }
    edges
}

/// Generate degree-conserving multi-vertex fission rules (`new_vars = 2..8`) where old Big-Bang vertices
/// NEVER accumulate unbounded hub degree, forcing genuine relativistic locality (`D ~ V^(1/d_H)`) and
/// homology-preserving 3D cellular soap-foam manifolds (`partial_1(RHS) == partial_1(LHS)`)!
fn random_local_fission_genome(generation: u32, idx: usize, rng: &mut Rng64) -> RuleGenome {
    // Branch 1 (36%): Homology-Conserving 3D Cubic / Cellular Soap-Foam Fission (`partial_1 RHS == partial_1 LHS`)
    // Eliminates internal 2-complex tears (unlocking gapless IR photons) while bounding vertex degree!
    if rng.chance(36, 100) {
        let seed_edges = vec![
            vec![0, 1, 2, 3],
            vec![2, 1, 5, 6],
            vec![7, 6, 5, 4],
            vec![4, 5, 1, 0],
            vec![3, 2, 6, 7],
            vec![4, 0, 3, 7],
        ];
        let grow_lhs = vec![vec![0, 1, 2, 3], vec![2, 1, 4, 5]];

        let mut grow_rhs = match rng.usize_below(3) {
            0 => {
                // Twin-Cube Shared-Septum 3D Masonry Wall (`c2_3d_brick_wall` family: two adjacent 3D cubes
                // welded across shared interior wall `[7, 2, 11, 10]` so random walks diffuse in 3D `d_S > 2.1`
                // while preserving exact 1-boundary homology `partial_1 RHS == partial_1 LHS`!)
                let mut base = vec![
                    vec![1, 6, 3, 0],
                    vec![3, 6, 9, 8],
                    vec![1, 4, 7, 6],
                    vec![7, 4, 5, 2],
                    vec![7, 10, 9, 6],
                    vec![9, 10, 11, 8],
                    vec![7, 2, 11, 10],
                    vec![2, 3, 8, 11],
                    vec![7, 4, 12, 10],
                    vec![4, 5, 13, 12],
                    vec![5, 2, 11, 13],
                    vec![11, 10, 12, 13],
                ];
                match rng.usize_below(5) {
                    0 => base.push(vec![2, 3, 6, 7]),
                    1 => {
                        base.push(vec![2, 3, 6, 7]);
                        base.push(vec![6, 7, 10, 9]);
                    }
                    2 => {
                        base.push(vec![2, 3, 6, 7]);
                        base.push(vec![7, 4, 5, 2]);
                    }
                    3 => {
                        base.push(vec![2, 3, 6, 7]);
                        base.push(vec![8, 9, 12, 13]);
                    }
                    _ => {}
                }
                base
            }
            1 => {
                // Alternate Left-Twin 3D Masonry Wall (extrudes P1=[1,6,3,0] and P4=[3,6,7,2] sharing [3,6,9,8]!)
                let mut base = vec![
                    vec![1, 6, 3, 0],
                    vec![3, 6, 9, 8],
                    vec![1, 4, 7, 6],
                    vec![7, 4, 5, 2],
                    vec![7, 10, 9, 6],
                    vec![9, 10, 11, 8],
                    vec![7, 2, 11, 10],
                    vec![2, 3, 8, 11],
                    vec![1, 6, 9, 12],
                    vec![0, 1, 12, 13],
                    vec![3, 0, 13, 8],
                    vec![8, 13, 12, 9],
                ];
                if rng.chance(75, 100) {
                    base.push(vec![2, 3, 6, 7]);
                }
                base
            }
            _ => {
                // Compact 3D Bicube Cellular Foam with lateral cross-walls
                let mut base = vec![
                    vec![1, 6, 3, 0],
                    vec![3, 6, 9, 8],
                    vec![1, 4, 7, 6],
                    vec![7, 4, 5, 2],
                    vec![7, 10, 9, 6],
                    vec![9, 10, 11, 8],
                    vec![7, 2, 11, 10],
                    vec![2, 3, 8, 11],
                    vec![2, 3, 6, 7],
                ];
                match rng.usize_below(3) {
                    0 => base.push(vec![1, 6, 8, 0]),
                    1 => base.push(vec![4, 7, 10, 5]),
                    _ => {
                        base.push(vec![1, 6, 8, 0]);
                        base.push(vec![4, 7, 10, 5]);
                    }
                }
                base
            }
        };

        // Homology-preserving cyclic shifts on RHS faces diversify causal matching order & chiral holonomy!
        for ei in 2..grow_rhs.len() {
            if rng.chance(45, 100) {
                grow_rhs[ei].rotate_left(rng.usize_below(4));
            }
        }

        let (anneal_lhs, anneal_rhs) = if rng.chance(60, 100) {
            (None, None)
        } else {
            match rng.usize_below(2) {
                0 => (
                    Some(vec![vec![0, 1, 2, 3], vec![3, 2, 4, 5]]),
                    Some(vec![vec![1, 2, 4, 5], vec![0, 1, 5, 3]]),
                ),
                _ => (
                    Some(vec![vec![0, 1, 2, 3], vec![0, 3, 4, 5]]),
                    Some(vec![vec![1, 2, 3, 4], vec![1, 4, 5, 0]]),
                ),
            }
        };

        return RuleGenome {
            id: format!("g{generation:04}_{idx:04}_foam4"),
            generation,
            lineage: "manifold_foam_4ary".to_string(),
            arity: 4,
            seed_edges,
            grow_lhs,
            grow_rhs,
            anneal_lhs,
            anneal_rhs,
            anneal_every: 1 + rng.u32_below(3),
            anneal_passes: 1 + rng.u32_below(2),
            post_cool_sweeps: rng.u32_below(2),
            valence_cap: 18 + rng.u32_below(11),
            ricci_anneal: true,
            stellar_3d: false,
            braid_variant: 0,
            coupling: "chiral_sm".to_string(),
        };
    }

    if rng.chance(32, 100) {
        // 4-ary Closed-Loop Plaquette Mitosis (`2 -> 4` or `2 -> 5` with 2-3 fresh vertices)
        let grow_lhs = match rng.usize_below(4) {
            0 => vec![vec![0, 1, 2, 3], vec![1, 2, 4, 5]],
            1 => vec![vec![0, 1, 2, 3], vec![2, 1, 4, 5]],
            2 => vec![vec![0, 1, 2, 3], vec![0, 1, 4, 5]],
            _ => vec![vec![0, 1, 2, 3], vec![2, 3, 4, 0]],
        };
        let next_v = grow_lhs.iter().flatten().copied().max().unwrap_or(3) + 1;

        let mut grow_rhs = if rng.chance(58, 100) {
            // Procedural token-conserving plaquette partition:
            // Exact 8 old tokens from `grow_lhs` + 2 fresh vertices (x4 = 8) or 3 fresh vertices (x4 = 12)!
            let mut old_pool: Vec<u32> = grow_lhs.iter().flatten().copied().collect();
            for i in (1..old_pool.len()).rev() {
                let j = rng.usize_below(i + 1);
                old_pool.swap(i, j);
            }
            let num_fresh = if rng.chance(55, 100) { 2u32 } else { 3u32 };
            // Seed two plaquettes sharing fresh seam `(next_v, next_v + 1)` so growth is self-sustaining!
            let o0 = old_pool.pop().unwrap();
            let mut o1 = old_pool.pop().unwrap();
            if o1 == o0 && !old_pool.is_empty() {
                let k = old_pool.len() - 1;
                std::mem::swap(&mut o1, &mut old_pool[k]);
            }
            let o2 = old_pool.pop().unwrap();
            let mut o3 = old_pool.pop().unwrap();
            if o3 == o2 && !old_pool.is_empty() {
                let k = old_pool.len() - 1;
                std::mem::swap(&mut o3, &mut old_pool[k]);
            }
            let p_a = vec![o0, next_v, next_v + 1, o1];
            let p_b = if rng.chance(50, 100) {
                vec![next_v, next_v + 1, o2, o3]
            } else {
                vec![next_v + 1, next_v, o2, o3]
            };
            // Remaining tokens: 4 old tokens + remaining fresh copies
            let mut rem = old_pool;
            rem.extend([next_v, next_v, next_v + 1, next_v + 1]);
            if num_fresh == 3 {
                rem.extend([next_v + 2, next_v + 2, next_v + 2, next_v + 2]);
            }
            let mut rest = partition_tokens_into_distinct_tuples(rem, 4, rng);
            let mut out = vec![p_a, p_b];
            out.append(&mut rest);
            out
        } else {
            match rng.usize_below(4) {
                0 => vec![
                    vec![0, 1, next_v, 3],
                    vec![1, 4, next_v + 1, next_v],
                    vec![next_v, next_v + 1, (next_v - 1).min(5), 2],
                    vec![next_v + 1, 4, (next_v - 1).min(5), next_v],
                ],
                1 => vec![
                    vec![0, next_v, next_v + 1, 3],
                    vec![next_v, 1, 2, next_v + 1],
                    vec![1, 4, next_v + 2, next_v],
                    vec![next_v + 1, 2, (next_v - 1).min(5), next_v + 2],
                ],
                2 => vec![
                    vec![0, 1, next_v, next_v + 1],
                    vec![next_v, 2, 3, next_v + 1],
                    vec![next_v + 1, 1, 4, next_v + 2],
                    vec![next_v + 2, (next_v - 1).min(5), 2, next_v],
                ],
                _ => vec![
                    vec![0, next_v, 2, 3],
                    vec![next_v, 1, next_v + 1, 2],
                    vec![1, 4, (next_v - 1).min(5), next_v + 1],
                    vec![next_v + 1, (next_v - 1).min(5), next_v, 0],
                ],
            }
        };
        for e in &mut grow_rhs {
            if rng.chance(45, 100) {
                e.rotate_left(rng.usize_below(4));
            }
        }
        let seed_edges = vec![
            vec![0, 1, 2, 3],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![1, 2, 6, 5],
            vec![2, 3, 7, 6],
            vec![3, 0, 4, 7],
        ];
        let anneal_lhs = Some(vec![vec![0, 1, 2, 3], vec![1, 2, 4, 5]]);
        let anneal_rhs = Some(match rng.usize_below(2) {
            0 => vec![vec![0, 1, 4, 3], vec![1, 2, 5, 4]],
            _ => vec![vec![0, 4, 2, 3], vec![4, 1, 2, 5]],
        });

        return RuleGenome {
            id: format!("g{generation:04}_{idx:04}_loc4"),
            generation,
            lineage: "local_fission_4ary".to_string(),
            arity: 4,
            seed_edges,
            grow_lhs,
            grow_rhs,
            anneal_lhs,
            anneal_rhs,
            anneal_every: 1,
            anneal_passes: 1 + rng.u32_below(3),
            post_cool_sweeps: rng.u32_below(2) * 2,
            valence_cap: 18 + rng.u32_below(11),
            ricci_anneal: true,
            stellar_3d: false,
            braid_variant: 0,
            coupling: "chiral_sm".to_string(),
        };
    }

    // 3-ary Degree-Balanced Simplicial Fission (`2 -> 4` or `2 -> 5` with 2-3 fresh vertices `4, 5, [6]`)
    // Old vertices {0, 1, 2, 3} never exceed their LHS multiplicity, eliminating permanent Big Bang super-hubs!
    let grow_lhs = match rng.usize_below(6) {
        0 => vec![vec![0, 1, 2], vec![1, 2, 3]],
        1 => vec![vec![0, 1, 2], vec![2, 1, 3]],
        2 => vec![vec![0, 1, 2], vec![2, 0, 3]],
        3 => vec![vec![0, 1, 2], vec![0, 2, 3]],
        4 => vec![vec![0, 1, 2], vec![1, 0, 3]],
        _ => vec![vec![0, 1, 2], vec![0, 1, 3]],
    };

    let mut grow_rhs = if rng.chance(60, 100) {
        // Procedural token-conserving simplicial partition:
        // Exact 6 old tokens from `grow_lhs` + 2 fresh vertices (x3 = 6) or 3 fresh vertices (x3 = 9)!
        let mut old_pool: Vec<u32> = grow_lhs.iter().flatten().copied().collect();
        for i in (1..old_pool.len()).rev() {
            let j = rng.usize_below(i + 1);
            old_pool.swap(i, j);
        }
        let num_fresh = if rng.chance(50, 100) { 2u32 } else { 3u32 };
        let o0 = old_pool.pop().unwrap();
        let o1 = old_pool.pop().unwrap();
        let t_a = vec![o0, 4, 5];
        let t_b = if rng.chance(50, 100) {
            vec![5, 4, o1]
        } else {
            vec![4, 5, o1]
        };
        let mut rem = old_pool; // 4 remaining old tokens
        rem.extend([4, 5]);
        if num_fresh == 3 {
            rem.extend([6, 6, 6]);
        }
        let mut rest = partition_tokens_into_distinct_tuples(rem, 3, rng);
        let mut out = vec![t_a, t_b];
        out.append(&mut rest);
        out
    } else {
        match rng.usize_below(6) {
            0 => vec![
                vec![0, 1, 4],
                vec![2, 3, 5],
                vec![1, 5, 4],
                vec![4, 5, 2],
            ],
            1 => vec![
                vec![0, 4, 2],
                vec![1, 3, 5],
                vec![4, 1, 5],
                vec![5, 2, 4],
            ],
            2 => vec![
                vec![0, 1, 4],
                vec![3, 2, 5],
                vec![4, 5, 1],
                vec![5, 4, 6],
                vec![6, 2, 4],
            ],
            3 => vec![
                vec![0, 4, 1],
                vec![2, 5, 3],
                vec![4, 2, 6],
                vec![6, 5, 4],
                vec![5, 6, 1],
            ],
            4 => vec![
                vec![1, 4, 0],
                vec![3, 5, 2],
                vec![4, 5, 1],
                vec![5, 2, 4],
            ],
            _ => vec![
                vec![0, 4, 5],
                vec![1, 5, 4],
                vec![2, 4, 6],
                vec![3, 6, 5],
                vec![5, 6, 2],
            ],
        }
    };

    for e in &mut grow_rhs {
        if rng.chance(45, 100) {
            e.rotate_left(rng.usize_below(3));
        }
        if rng.chance(25, 100) {
            e.swap(0, 1);
        }
    }

    let (anneal_lhs, anneal_rhs) = match rng.usize_below(3) {
        0 => (
            Some(vec![vec![0, 1, 2], vec![1, 0, 3]]),
            Some(vec![vec![0, 3, 2], vec![3, 1, 2]]),
        ),
        1 => (
            Some(vec![vec![0, 1, 2], vec![1, 2, 3]]),
            Some(vec![vec![0, 1, 3], vec![0, 3, 2]]),
        ),
        _ => (
            Some(vec![vec![0, 1, 2], vec![2, 0, 3]]),
            Some(vec![vec![1, 3, 2], vec![3, 1, 0]]),
        ),
    };

    // Closed tetrahedral 4-face or octahedral 8-face seed so every vertex starts symmetrically without hubs!
    let seed_edges = if rng.chance(55, 100) {
        vec![
            vec![0, 1, 2],
            vec![1, 2, 3],
            vec![2, 3, 0],
            vec![3, 0, 1],
        ]
    } else {
        vec![
            vec![0, 1, 2],
            vec![0, 2, 3],
            vec![0, 3, 4],
            vec![0, 4, 1],
            vec![5, 2, 1],
            vec![5, 3, 2],
            vec![5, 4, 3],
            vec![5, 1, 4],
        ]
    };

    RuleGenome {
        id: format!("g{generation:04}_{idx:04}_loc3"),
        generation,
        lineage: "local_fission_3ary".to_string(),
        arity: 3,
        seed_edges,
        grow_lhs,
        grow_rhs,
        anneal_lhs,
        anneal_rhs,
        anneal_every: 1,
        anneal_passes: 1 + rng.u32_below(3),
        post_cool_sweeps: rng.u32_below(2) * 2,
        valence_cap: 18 + rng.u32_below(11),
        ricci_anneal: true,
        stellar_3d: false,
        braid_variant: 0,
        coupling: "chiral_sm".to_string(),
    }
}

fn random_simplicial_3ary_genome(generation: u32, idx: usize, rng: &mut Rng64) -> RuleGenome {
    let lhs_len = if rng.chance(25, 100) { 1 } else { 2 };
    let (grow_lhs, num_lhs_v) = if lhs_len == 1 {
        (vec![vec![0, 1, 2]], 3u32)
    } else {
        // Connected 2-edge 3-ary LHS sharing 2 vertices (hinge) in varied orientations!
        let second = match rng.usize_below(6) {
            0 => vec![0, 2, 3],
            1 => vec![1, 2, 3],
            2 => vec![2, 1, 3],
            3 => vec![2, 0, 3],
            4 => vec![1, 0, 3],
            _ => vec![0, 1, 3],
        };
        (vec![vec![0, 1, 2], second], 4u32)
    };

    let rhs_count = if lhs_len == 1 {
        3
    } else {
        3 + rng.usize_below(2) // 3 or 4
    };
    let new_vars = 1 + rng.u32_below(2); // 1 or 2 new vertices
    let total_v = num_lhs_v + new_vars;

    let mut grow_rhs = Vec::with_capacity(rhs_count);
    for r_i in 0..rhs_count {
        let nv = num_lhs_v + ((r_i as u32) % new_vars);
        let a = rng.u32_below(num_lhs_v);
        let mut b = rng.u32_below(total_v);
        if b == a {
            b = (a + 1) % num_lhs_v;
        }
        // Vary slot placement of new vertex `nv` across (0, 1, 2) so new edges remain matchable!
        let edge = match (r_i + rng.usize_below(3)) % 3 {
            0 => vec![nv, a, b],
            1 => vec![a, nv, b],
            _ => vec![a, b, nv],
        };
        grow_rhs.push(edge);
    }

    // Optional 2->2 reversible Pachner bistellar flip (anneals degree hotspots without changing volume!)
    let (anneal_lhs, anneal_rhs) = if rng.chance(65, 100) {
        let al = match rng.usize_below(3) {
            0 => vec![vec![0, 1, 2], vec![1, 0, 3]],
            1 => vec![vec![0, 1, 2], vec![0, 2, 3]],
            _ => vec![vec![0, 1, 2], vec![2, 1, 3]],
        };
        let ar = match rng.usize_below(3) {
            0 => vec![vec![2, 3, 0], vec![3, 2, 1]],
            1 => vec![vec![1, 3, 2], vec![3, 1, 0]],
            _ => vec![vec![0, 3, 1], vec![1, 3, 2]],
        };
        (Some(al), Some(ar))
    } else {
        (None, None)
    };

    let seed_edges = match rng.usize_below(4) {
        0 => vec![vec![0, 1, 2], vec![0, 2, 0]],
        1 => vec![vec![0, 1, 2], vec![1, 0, 2]],
        2 => vec![vec![0, 1, 2], vec![1, 2, 3], vec![2, 3, 0], vec![3, 0, 1]],
        _ => vec![vec![0, 1, 2], vec![2, 0, 1]],
    };

    RuleGenome {
        id: format!("g{generation:04}_{idx:04}_s3"),
        generation,
        lineage: "random_simplicial_3ary".to_string(),
        arity: 3,
        seed_edges,
        grow_lhs,
        grow_rhs,
        anneal_lhs,
        anneal_rhs,
        anneal_every: 1 + rng.u32_below(2),
        anneal_passes: 1,
        post_cool_sweeps: 0,
        valence_cap: 0,
        ricci_anneal: false,
        stellar_3d: false,
        braid_variant: 0,
        coupling: "chiral_sm".to_string(),
    }
}

fn random_string_net_4ary_genome(generation: u32, idx: usize, rng: &mut Rng64) -> RuleGenome {
    // 4-ary closed-loop plaquette rules (every hyperedge `(v0, v1, v2, v3)` forms a 4-cycle plaquette!)
    let (grow_lhs, num_lhs_v) = match rng.usize_below(4) {
        0 => (vec![vec![0, 1, 2, 3]], 4u32),
        1 => (vec![vec![0, 1, 2, 3], vec![1, 0, 4, 5]], 6u32),
        2 => (vec![vec![0, 1, 2, 3], vec![0, 1, 4, 5]], 6u32),
        _ => (vec![vec![0, 1, 2, 3], vec![2, 3, 4, 0]], 5u32),
    };

    let rhs_count = if grow_lhs.len() == 1 {
        2 + rng.usize_below(2) // 2 or 3
    } else {
        3 + rng.usize_below(2) // 3 or 4
    };
    let new_vars = 1 + rng.u32_below(3);
    let total_v = num_lhs_v + new_vars;

    let mut grow_rhs = Vec::with_capacity(rhs_count);
    for r_i in 0..rhs_count {
        // Construct 4 distinct vertices so every 4-tuple forms a valid non-degenerate closed 4-loop plaquette!
        let mut tuple = Vec::with_capacity(4);
        let nv = num_lhs_v + ((r_i as u32) % new_vars);
        tuple.push(nv);
        let mut attempts = 0;
        while tuple.len() < 4 && attempts < 24 {
            let cand = rng.u32_below(total_v);
            if !tuple.contains(&cand) {
                tuple.push(cand);
            }
            attempts += 1;
        }
        while tuple.len() < 4 {
            tuple.push((tuple.len() as u32) % total_v);
        }
        // Cyclically shift tuple by `r_i` so all 4 slots participate symmetrically
        let shift = (r_i + rng.usize_below(4)) % 4;
        tuple.rotate_left(shift);
        grow_rhs.push(tuple);
    }

    // Optional 2->2 closed-loop reconnection move (Levin-Wen string-net saddle reconnection!)
    let (anneal_lhs, anneal_rhs) = if rng.chance(70, 100) {
        let al = vec![vec![0, 1, 2, 3], vec![1, 2, 4, 5]];
        let ar = match rng.usize_below(2) {
            0 => vec![vec![0, 1, 4, 3], vec![1, 2, 5, 4]],
            _ => vec![vec![0, 4, 2, 3], vec![4, 1, 2, 5]],
        };
        (Some(al), Some(ar))
    } else {
        (None, None)
    };

    // Elementary 3D cube seed (6 faces of a 3D cube = closed surface of 8 vertices!) or 2-plaquette pillow
    let seed_edges = if rng.chance(60, 100) {
        vec![
            vec![0, 1, 2, 3],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![1, 2, 6, 5],
            vec![2, 3, 7, 6],
            vec![3, 0, 4, 7],
        ]
    } else {
        vec![vec![0, 1, 2, 3], vec![1, 0, 4, 5], vec![2, 3, 5, 4]]
    };

    RuleGenome {
        id: format!("g{generation:04}_{idx:04}_sn4"),
        generation,
        lineage: "string_net_4ary".to_string(),
        arity: 4,
        seed_edges,
        grow_lhs,
        grow_rhs,
        anneal_lhs,
        anneal_rhs,
        anneal_every: 1 + rng.u32_below(2),
        anneal_passes: 1,
        post_cool_sweeps: 0,
        valence_cap: 0,
        ricci_anneal: false,
        stellar_3d: false,
        braid_variant: 0,
        coupling: "chiral_sm".to_string(),
    }
}

fn mutate_genome_with_policy(
    parent: &RuleGenome,
    generation: u32,
    idx: usize,
    policy: MutationPolicy,
    rng: &mut Rng64,
) -> RuleGenome {
    if policy.enforce_strict_locality {
        let mut child = parent.clone();
        child.id = format!("g{generation:04}_{idx:04}_lmu");
        child.generation = generation;
        child.lineage = format!("loc_mut({})", parent.id);
        let roll = rng.u32_below(100);
        if roll < 52 {
            // Homology-preserving cyclic shift of 1 or 2 RHS plaquettes (preserves exact 1-boundary & degrees!)
            if !child.grow_rhs.is_empty() {
                let n_rot = 1 + rng.usize_below(2);
                for _ in 0..n_rot {
                    let ei = rng.usize_below(child.grow_rhs.len());
                    let len = child.grow_rhs[ei].len();
                    if len >= 2 {
                        child.grow_rhs[ei].rotate_left(1 + rng.usize_below(len - 1));
                    }
                }
            }
        } else if roll < 74 && child.grow_rhs.len() >= 2 {
            // Reorder RHS hyperedges (changes causal priority & gauge propagation without tearing homology!)
            let e1 = rng.usize_below(child.grow_rhs.len());
            let mut e2 = rng.usize_below(child.grow_rhs.len());
            if e2 == e1 {
                e2 = (e1 + 1) % child.grow_rhs.len();
            }
            child.grow_rhs.swap(e1, e2);
        } else if roll < 90 {
            // Tune or toggle reversible saddle annealer & cooling sweeps
            if rng.chance(35, 100) {
                child.anneal_lhs = None;
                child.anneal_rhs = None;
            } else if let Some(ref mut ar) = child.anneal_rhs {
                if !ar.is_empty() {
                    let ei = rng.usize_below(ar.len());
                    ar[ei].rotate_left(1);
                }
            } else if child.arity == 4 {
                child.anneal_lhs = Some(vec![vec![0, 1, 2, 3], vec![3, 2, 4, 5]]);
                child.anneal_rhs = Some(vec![vec![1, 2, 4, 5], vec![0, 1, 5, 3]]);
            }
            child.anneal_every = 1 + (child.anneal_every % 3);
            child.ricci_anneal = true;
            child.valence_cap = 18 + rng.u32_below(11);
        } else {
            // Reverse one internal septum plaquette orientation (tunes chiral SU(2)_L -I_2 braid density!)
            if child.grow_rhs.len() > 8 {
                let last = child.grow_rhs.len() - 1;
                child.grow_rhs[last].reverse();
            } else if !child.grow_rhs.is_empty() {
                child.grow_rhs[0].rotate_left(1);
            }
        }
        return child;
    }

    if rng.chance(policy.twist_mutation_pct, 100) {
        let mut child = parent.clone();
        child.id = format!("g{generation:04}_{idx:04}_tws");
        child.generation = generation;
        child.lineage = format!("twist({})", parent.id);
        if !child.grow_rhs.is_empty() {
            let ei = rng.usize_below(child.grow_rhs.len());
            let len = child.grow_rhs[ei].len();
            if len >= 2 {
                let a = rng.usize_below(len);
                let b = (a + 1) % len;
                child.grow_rhs[ei].swap(a, b);
            }
        }
        return child;
    }
    mutate_genome(parent, generation, idx, rng)
}

fn mutate_genome(parent: &RuleGenome, generation: u32, idx: usize, rng: &mut Rng64) -> RuleGenome {
    let mut child = parent.clone();
    child.id = format!("g{generation:04}_{idx:04}_mut");
    child.generation = generation;
    child.lineage = format!("mut({})", parent.id);

    let max_var = child
        .grow_lhs
        .iter()
        .chain(child.grow_rhs.iter())
        .flat_map(|e| e.iter().copied())
        .max()
        .unwrap_or(3)
        + 1;

    match rng.usize_below(5) {
        0 => {
            // Rotate or transpose slots in one grow_rhs hyperedge (tunes chirality & loop closure!)
            if !child.grow_rhs.is_empty() {
                let ei = rng.usize_below(child.grow_rhs.len());
                let len = child.grow_rhs[ei].len();
                if len >= 2 {
                    if rng.chance(50, 100) {
                        child.grow_rhs[ei].rotate_left(1);
                    } else {
                        let a = rng.usize_below(len);
                        let b = (a + 1) % len;
                        child.grow_rhs[ei].swap(a, b);
                    }
                }
            }
        }
        1 => {
            // Rewire one vertex slot in grow_rhs
            if !child.grow_rhs.is_empty() {
                let ei = rng.usize_below(child.grow_rhs.len());
                let si = rng.usize_below(child.grow_rhs[ei].len());
                child.grow_rhs[ei][si] = rng.u32_below(max_var);
            }
        }
        2 => {
            // Mutate or toggle the reversible annealing rule
            if let Some(ref mut ar) = child.anneal_rhs {
                if !ar.is_empty() {
                    let ei = rng.usize_below(ar.len());
                    ar[ei].rotate_left(1);
                }
            } else if child.arity == 3 {
                child.anneal_lhs = Some(vec![vec![0, 1, 2], vec![1, 0, 3]]);
                child.anneal_rhs = Some(vec![vec![2, 3, 0], vec![3, 2, 1]]);
            } else if child.arity == 4 {
                child.anneal_lhs = Some(vec![vec![0, 1, 2, 3], vec![1, 2, 4, 5]]);
                child.anneal_rhs = Some(vec![vec![0, 1, 4, 3], vec![1, 2, 5, 4]]);
            }
        }
        3 => {
            // Add or remove one RHS hyperedge (within [2..5])
            if child.grow_rhs.len() < 5 && rng.chance(50, 100) {
                let mut new_e = child.grow_rhs[rng.usize_below(child.grow_rhs.len())].clone();
                new_e.rotate_right(1);
                child.grow_rhs.push(new_e);
            } else if child.grow_rhs.len() > 2 {
                let drop_i = rng.usize_below(child.grow_rhs.len());
                child.grow_rhs.remove(drop_i);
            }
        }
        _ => {
            child.anneal_every = 1 + (child.anneal_every % 3);
        }
    }

    child
}

fn crossover_and_mutate(
    p1: &RuleGenome,
    p2: &RuleGenome,
    generation: u32,
    idx: usize,
    policy: MutationPolicy,
    rng: &mut Rng64,
) -> RuleGenome {
    if p1.arity != p2.arity {
        return mutate_genome_with_policy(p1, generation, idx, policy, rng);
    }
    let mut child = p1.clone();
    child.id = format!("g{generation:04}_{idx:04}_xov");
    child.generation = generation;
    child.lineage = format!("xov({},{})", p1.id, p2.id);
    // Inherit annealing rule or seed motif from second parent `p2`
    if rng.chance(50, 100) {
        child.anneal_lhs = p2.anneal_lhs.clone();
        child.anneal_rhs = p2.anneal_rhs.clone();
        child.anneal_every = p2.anneal_every;
        child.anneal_passes = p2.anneal_passes;
    } else {
        child.seed_edges = p2.seed_edges.clone();
    }
    mutate_genome_with_policy(&child, generation, idx, policy, rng)
}

/// Evolve a `RuleGenome` with interleaved cosmological expansion (`grow`) and reversible smoothing (`anneal`).
pub fn evolve_genome(
    genome: &RuleGenome,
    max_steps: u32,
    max_edges: usize,
    max_events_per_step: usize,
    reverse_tiebreak: bool,
) -> EvolutionResult {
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
    let mut dag = CausalDag::new();
    let mut history = Vec::with_capacity((max_steps + 1) as usize);
    history.push(StepSnapshot {
        step: 0,
        num_vertices: hg.num_active_vertices(),
        num_edges: hg.num_alive_edges(),
        events_in_step: 0,
        total_events: 0,
    });

    let anneal_period = genome.anneal_every.max(1);

    for s in 1..=max_steps {
        if hg.num_alive_edges() >= max_edges || hg.num_alive_edges() == 0 {
            break;
        }
        let mut evs = if genome.stellar_3d {
            step_stellar_3d(
                &mut hg,
                coupling,
                genome.braid_variant,
                Some(&mut dag),
                max_events_per_step,
                reverse_tiebreak,
                genome.valence_cap,
            )
        } else {
            step_foliation_regulated(
                &mut hg,
                &grow_rule,
                Some(&mut dag),
                max_events_per_step,
                reverse_tiebreak,
                genome.valence_cap,
                false,
            )
        };
        if let Some(ref ar) = anneal_rule {
            if s % anneal_period == 0 && hg.num_alive_edges() > 4 {
                for p in 0..genome.anneal_passes.max(1) {
                    let rev = reverse_tiebreak ^ (p % 2 == 1);
                    let a_evs = step_foliation_regulated(
                        &mut hg,
                        ar,
                        Some(&mut dag),
                        max_events_per_step.max(32),
                        rev,
                        genome.valence_cap,
                        genome.ricci_anneal,
                    );
                    evs += a_evs;
                    if a_evs == 0 {
                        break;
                    }
                }
            }
        }
        history.push(StepSnapshot {
            step: hg.step,
            num_vertices: hg.num_active_vertices(),
            num_edges: hg.num_alive_edges(),
            events_in_step: evs,
            total_events: dag.events.len(),
        });
        if evs == 0 {
            break;
        }
    }

    // Optional Post-Expansion Recombination Cooling Epoch: pure volume-preserving 2->2 Pachner sweeps!
    if let Some(ref ar) = anneal_rule {
        for c_idx in 0..genome.post_cool_sweeps {
            if hg.num_alive_edges() <= 4 {
                break;
            }
            let rev = reverse_tiebreak ^ (c_idx % 2 == 1);
            let a_evs = step_foliation_regulated(
                &mut hg,
                ar,
                Some(&mut dag),
                max_events_per_step.max(64),
                rev,
                genome.valence_cap,
                genome.ricci_anneal,
            );
            history.push(StepSnapshot {
                step: hg.step,
                num_vertices: hg.num_active_vertices(),
                num_edges: hg.num_alive_edges(),
                events_in_step: a_evs,
                total_events: dag.events.len(),
            });
            if a_evs == 0 {
                break;
            }
        }
    }

    EvolutionResult {
        final_graph: hg,
        causal_dag: dag,
        history,
    }
}

/// Evolve a `RuleGenome` along a rapidity-boosted observer foliation (`beta in (-0.92, 0.92)`).
pub fn evolve_genome_boosted(
    genome: &RuleGenome,
    beta: f64,
    max_steps: u32,
    max_edges: usize,
    max_events_per_step: usize,
) -> EvolutionResult {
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
    let mut dag = CausalDag::new();
    let mut history = Vec::with_capacity((max_steps + 1) as usize);
    history.push(StepSnapshot {
        step: 0,
        num_vertices: hg.num_active_vertices(),
        num_edges: hg.num_alive_edges(),
        events_in_step: 0,
        total_events: 0,
    });

    let anneal_period = genome.anneal_every.max(1);
    for s in 1..=max_steps {
        if hg.num_alive_edges() >= max_edges || hg.num_alive_edges() == 0 {
            break;
        }
        let mut evs = if genome.stellar_3d {
            step_stellar_3d_boosted(
                &mut hg,
                coupling,
                genome.braid_variant,
                Some(&mut dag),
                max_events_per_step,
                beta,
                genome.valence_cap,
            )
        } else {
            step_foliation_boosted(
                &mut hg,
                &grow_rule,
                Some(&mut dag),
                max_events_per_step,
                beta,
                genome.valence_cap,
                false,
            )
        };
        if let Some(ref ar) = anneal_rule {
            if s % anneal_period == 0 && hg.num_alive_edges() > 4 {
                for _p in 0..genome.anneal_passes.max(1) {
                    let a_evs = step_foliation_boosted(
                        &mut hg,
                        ar,
                        Some(&mut dag),
                        max_events_per_step.max(32),
                        beta,
                        genome.valence_cap,
                        genome.ricci_anneal,
                    );
                    evs += a_evs;
                    if a_evs == 0 {
                        break;
                    }
                }
            }
        }
        history.push(StepSnapshot {
            step: hg.step,
            num_vertices: hg.num_active_vertices(),
            num_edges: hg.num_alive_edges(),
            events_in_step: evs,
            total_events: dag.events.len(),
        });
        if evs == 0 {
            break;
        }
    }

    EvolutionResult {
        final_graph: hg,
        causal_dag: dag,
        history,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FastGenomeEval {
    pub genome: RuleGenome,
    pub genome_hash: String,
    pub passed_stage0: bool,
    pub passed_stage1: bool,
    pub reject_reason: String,
    pub vertices: usize,
    pub hyperedges: usize,
    pub plaquettes_2d: usize,
    pub max_degree: usize,
    pub max_geodesic_radius: u32,
    pub connected_fraction: f64,
    pub hausdorff_dimension: f64,
    pub std_forman_ricci: f64,
    pub confluence_rate: f64,
    pub foliation_drift: f64,
    pub horizon_overlap: f64,
    pub fast_rank_score: f64,
}

/// Evaluate an entire generation of `RuleGenome`s in parallel across all CPU cores via `rayon`.
pub fn screen_genomes_parallel(
    genomes: &[RuleGenome],
    stage0_steps: u32,
    stage0_max_edges: usize,
    enforce_strict_locality: bool,
) -> Vec<FastGenomeEval> {
    genomes
        .par_iter()
        .map(|g| evaluate_single_genome_fast(g, stage0_steps, stage0_max_edges, enforce_strict_locality))
        .collect()
}

fn evaluate_single_genome_fast(
    genome: &RuleGenome,
    stage0_steps: u32,
    stage0_max_edges: usize,
    enforce_strict_locality: bool,
) -> FastGenomeEval {
    let ghash = genome.genome_hash_hex();
    let evo = evolve_genome(genome, stage0_steps, stage0_max_edges, 256, false);
    let proj = build_spatial_projection(&evo.final_graph);
    let geom = compute_geometry_report(
        &evo.final_graph,
        &proj,
        &evo.causal_dag,
        &evo.history,
        9,
        24,
    );

    if geom.num_hyperedges < 90 || geom.num_vertices < 32 {
        return failed_eval(genome, ghash, "halted_or_pocket_universe", &geom, 0, 0);
    }
    if geom.connected_fraction < 0.72 {
        return failed_eval(genome, ghash, "disconnected_dust", &geom, 0, 0);
    }
    if geom.hausdorff_dimension < 1.65 {
        return failed_eval(genome, ghash, "low_dim_filament", &geom, 0, 0);
    }
    let deg_cap = if enforce_strict_locality { 64 } else { 72 };
    let hub_outlier = enforce_strict_locality
        && (geom.max_degree as f64) > (6.8 * geom.mean_degree + 8.0);
    if geom.hausdorff_dimension > 5.0 || geom.max_degree > deg_cap || hub_outlier {
        return failed_eval(genome, ghash, "nonlocal_hub_or_expander", &geom, 0, 0);
    }

    let d_s_fast = estimate_fast_spectral_dim(&proj.adj);
    if enforce_strict_locality && d_s_fast < 1.92 {
        return failed_eval(genome, ghash, "fractal_tree_low_spectral_dim", &geom, 0, 0);
    }

    // Check closed 2-plaquette count & geodesic radius (prevents 5-hop small-world wormhole shortcuts!)
    let cpx = extract_hypergraph_2complex(&evo.final_graph, None);
    let max_r = cpx
        .vertex_dist
        .iter()
        .copied()
        .filter(|&d| d != u32::MAX)
        .max()
        .unwrap_or(0);

    if cpx.num_plaquettes_2d < 8 {
        return failed_eval(genome, ghash, "no_closed_2_plaquettes", &geom, cpx.num_plaquettes_2d, max_r);
    }
    if enforce_strict_locality {
        // In a genuine 3D local manifold of V vertices, radius from centroid must grow like ~0.58 * V^(1/3)!
        let min_r = ((geom.num_vertices as f64).cbrt() * 0.58).floor() as u32;
        if max_r < min_r.max(4) {
            return failed_eval(genome, ghash, "small_world_wormhole_shortcut", &geom, cpx.num_plaquettes_2d, max_r);
        }
    }

    // Stage 1: Multiway confluence on primary expansion rule + Foliation tie-break drift on full genome
    let mw_confluence = if genome.stellar_3d {
        1.0
    } else {
        let grow_rule = RewriteRule::new(
            genome.id.clone(),
            genome.grow_lhs.clone(),
            genome.grow_rhs.clone(),
            genome.coupling_mode(),
        );
        let seed_hg = Hypergraph::from_seed(&genome.seed_edges, None, false);
        analyze_multiway(&seed_hg, &grow_rule, 3, 48, 20).confluence_rate
    };

    let evo_rev = evolve_genome(genome, stage0_steps, stage0_max_edges, 256, true);
    let proj_rev = build_spatial_projection(&evo_rev.final_graph);
    let geom_rev = compute_geometry_report(
        &evo_rev.final_graph,
        &proj_rev,
        &evo_rev.causal_dag,
        &evo_rev.history,
        7,
        20,
    );
    let foliation_drift = (geom.hausdorff_dimension - geom_rev.hausdorff_dimension).abs();

    let passed_s1 = (mw_confluence >= 0.45 && foliation_drift <= 0.65)
        || (foliation_drift <= 0.25 && geom.horizon_overlap_fraction >= 0.85);

    if !passed_s1 {
        return FastGenomeEval {
            genome: genome.clone(),
            genome_hash: ghash,
            passed_stage0: true,
            passed_stage1: false,
            reject_reason: "stage1_causal_variance".to_string(),
            vertices: geom.num_vertices,
            hyperedges: geom.num_hyperedges,
            plaquettes_2d: cpx.num_plaquettes_2d,
            max_degree: geom.max_degree,
            max_geodesic_radius: max_r,
            connected_fraction: geom.connected_fraction,
            hausdorff_dimension: geom.hausdorff_dimension,
            std_forman_ricci: geom.std_forman_ricci,
            confluence_rate: mw_confluence,
            foliation_drift,
            horizon_overlap: geom.horizon_overlap_fraction,
            fast_rank_score: 0.0,
        };
    }

    let dim_h_term = (1.0 - 0.42 * (geom.hausdorff_dimension - 3.0).abs()).max(0.0);
    let dim_s_term = (1.0 - 0.48 * (d_s_fast - 2.65).abs()).max(0.0);
    let dim_term = 0.50 * dim_h_term + 0.50 * dim_s_term;
    let smoothness_term = 1.0 / (1.0 + 0.04 * geom.std_forman_ricci);
    let plaq_ratio = (cpx.num_plaquettes_2d as f64 / geom.num_vertices.max(1) as f64).min(3.0) / 3.0;
    let cov_term = 0.5 * mw_confluence + 0.5 * (1.0 - foliation_drift.min(1.0));
    let locality_bonus = (max_r as f64 / ((geom.num_vertices as f64).cbrt().max(1.0))).min(1.5) / 1.5;

    let fast_score = 0.36 * dim_term
        + 0.18 * smoothness_term
        + 0.16 * cov_term
        + 0.18 * locality_bonus
        + 0.06 * plaq_ratio
        + 0.06 * geom.horizon_overlap_fraction;

    FastGenomeEval {
        genome: genome.clone(),
        genome_hash: ghash,
        passed_stage0: true,
        passed_stage1: true,
        reject_reason: "passed".to_string(),
        vertices: geom.num_vertices,
        hyperedges: geom.num_hyperedges,
        plaquettes_2d: cpx.num_plaquettes_2d,
        max_degree: geom.max_degree,
        max_geodesic_radius: max_r,
        connected_fraction: geom.connected_fraction,
        hausdorff_dimension: geom.hausdorff_dimension,
        std_forman_ricci: geom.std_forman_ricci,
        confluence_rate: mw_confluence,
        foliation_drift,
        horizon_overlap: geom.horizon_overlap_fraction,
        fast_rank_score: fast_score,
    }
}

fn failed_eval(
    genome: &RuleGenome,
    ghash: String,
    reason: &str,
    geom: &crate::geometry::GeometryReport,
    plaq: usize,
    max_r: u32,
) -> FastGenomeEval {
    FastGenomeEval {
        genome: genome.clone(),
        genome_hash: ghash,
        passed_stage0: false,
        passed_stage1: false,
        reject_reason: reason.to_string(),
        vertices: geom.num_vertices,
        hyperedges: geom.num_hyperedges,
        plaquettes_2d: plaq,
        max_degree: geom.max_degree,
        max_geodesic_radius: max_r,
        connected_fraction: geom.connected_fraction,
        hausdorff_dimension: geom.hausdorff_dimension,
        std_forman_ricci: geom.std_forman_ricci,
        confluence_rate: 0.0,
        foliation_drift: 0.0,
        horizon_overlap: geom.horizon_overlap_fraction,
        fast_rank_score: 0.0,
    }
}

/// Fast CPU lazy-random-walk spectral dimension estimate `d_S = -2 d(log P(tau))/d(log tau)`
/// over `tau = 1..8` from up to 14 evenly strided probe vertices (~15 microseconds per graph).
fn estimate_fast_spectral_dim(adj: &[Vec<usize>]) -> f64 {
    let n = adj.len();
    if n < 8 {
        return 0.0;
    }
    let probes = 14usize.min(n);
    let stride = (n / probes).max(1);
    let max_tau = 8usize;
    let mut ret_sum = vec![0.0f64; max_tau + 1];
    let mut p_cur = vec![0.0f64; n];
    let mut p_nxt = vec![0.0f64; n];
    let mut actual_probes = 0usize;

    for idx in (0..n).step_by(stride).take(probes) {
        if adj[idx].is_empty() {
            continue;
        }
        actual_probes += 1;
        p_cur.fill(0.0);
        p_cur[idx] = 1.0;
        ret_sum[0] += 1.0;
        for t in 1..=max_tau {
            p_nxt.fill(0.0);
            for u in 0..n {
                let pu = p_cur[u];
                if pu > 1e-12 {
                    p_nxt[u] += 0.5 * pu;
                    let deg = adj[u].len();
                    if deg > 0 {
                        let share = 0.5 * pu / (deg as f64);
                        for &w in &adj[u] {
                            p_nxt[w] += share;
                        }
                    } else {
                        p_nxt[u] += 0.5 * pu;
                    }
                }
            }
            std::mem::swap(&mut p_cur, &mut p_nxt);
            ret_sum[t] += p_cur[idx];
        }
    }

    if actual_probes == 0 {
        return 0.0;
    }
    let eq_floor = 2.2 / (n as f64);
    let mut slopes = Vec::with_capacity(max_tau);
    for t in 2..max_tau {
        let p1 = (ret_sum[t] / actual_probes as f64).max(1e-12);
        let p2 = (ret_sum[t + 1] / actual_probes as f64).max(1e-12);
        if p2 > eq_floor && p1 > p2 * 1.002 {
            let s = -2.0 * (p2.ln() - p1.ln()) / (((t + 1) as f64).ln() - (t as f64).ln());
            if s > 0.0 {
                slopes.push(s);
            }
        }
    }
    if slopes.is_empty() {
        return 1.5;
    }
    slopes.sort_by(|a, b| a.partial_cmp(b).unwrap());
    slopes[slopes.len() / 2]
}
