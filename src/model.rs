use serde::{Deserialize, Serialize};

/// Compact Standard Model discrete gauge & chirality register attached to a hyperedge.
///
/// Represents an element of discrete subgroups of U(1)_Y x SU(2)_L x SU(3)_C plus chirality:
/// - `u1`: Z_12 subgroup of U(1)_Y (0..12, representing exp(2*pi*i * k / 12))
/// - `su2`: Quaternion subgroup Q_8 subset SU(2)_L (0..8: +1, -1, +i, -i, +j, -j, +k, -k)
/// - `su3`: Non-abelian Weyl-Heisenberg subgroup H_3(Z_3) subset SU(3)_C (0..27 encoded as (a,b,c) in Z_3^3)
/// - `chirality`: -1 (left-handed), 0 (vector/neutral), +1 (right-handed)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GaugeRegister {
    pub u1: u8,
    pub su2: u8,
    pub su3: u8,
    pub chirality: i8,
}

/// Exact Q_8 multiplication table:
/// 0: +1, 1: -1, 2: +i, 3: -i, 4: +j, 5: -j, 6: +k, 7: -k
const Q8_MUL: [[u8; 8]; 8] = [
    [0, 1, 2, 3, 4, 5, 6, 7], // +1
    [1, 0, 3, 2, 5, 4, 7, 6], // -1
    [2, 3, 1, 0, 6, 7, 5, 4], // +i: i*i=-1, i*j=+k, i*k=-j
    [3, 2, 0, 1, 7, 6, 4, 5], // -i
    [4, 5, 7, 6, 1, 0, 2, 3], // +j: j*i=-k, j*j=-1, j*k=+i
    [5, 4, 6, 7, 0, 1, 3, 2], // -j
    [6, 7, 4, 5, 3, 2, 1, 0], // +k: k*i=+j, k*j=-i, k*k=-1
    [7, 6, 5, 4, 2, 3, 0, 1], // -k
];

const Q8_INV: [u8; 8] = [0, 1, 3, 2, 5, 4, 7, 6];

impl GaugeRegister {
    pub fn identity() -> Self {
        Self {
            u1: 0,
            su2: 0,
            su3: 0,
            chirality: 0,
        }
    }

    pub fn new(u1: u8, su2: u8, su3: u8, chirality: i8) -> Self {
        Self {
            u1: u1 % 12,
            su2: su2 % 8,
            su3: su3 % 27,
            chirality: chirality.clamp(-1, 1),
        }
    }

    /// Exact group product in Z_12 x Q_8 x H_3(Z_3)
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        let u1 = (self.u1 + rhs.u1) % 12;
        let su2 = Q8_MUL[(self.su2 % 8) as usize][(rhs.su2 % 8) as usize];

        // Decode H_3(Z_3): index = 9*a + 3*b + c
        let a1 = (self.su3 / 9) % 3;
        let b1 = (self.su3 / 3) % 3;
        let c1 = self.su3 % 3;

        let a2 = (rhs.su3 / 9) % 3;
        let b2 = (rhs.su3 / 3) % 3;
        let c2 = rhs.su3 % 3;

        // Heisenberg non-abelian product: (a1,b1,c1)*(a2,b2,c2) = (a1+a2, b1+b2, c1+c2 + a1*b2) mod 3
        let a = (a1 + a2) % 3;
        let b = (b1 + b2) % 3;
        let c = (c1 + c2 + a1 * b2) % 3;
        let su3 = 9 * a + 3 * b + c;

        let chirality = match (self.chirality, rhs.chirality) {
            (0, x) => x,
            (x, 0) => x,
            (x, y) if x == y => x,
            _ => 0,
        };

        Self {
            u1,
            su2,
            su3,
            chirality,
        }
    }

    /// Exact group inverse in Z_12 x Q_8 x H_3(Z_3)
    #[inline]
    pub fn inv(self) -> Self {
        let u1 = (12 - (self.u1 % 12)) % 12;
        let su2 = Q8_INV[(self.su2 % 8) as usize];

        let a = (self.su3 / 9) % 3;
        let b = (self.su3 / 3) % 3;
        let c = self.su3 % 3;

        // Inverse of (a, b, c) in H_3(Z_3) is (-a, -b, a*b - c) mod 3
        let ai = (3 - a) % 3;
        let bi = (3 - b) % 3;
        let ci = (3 + (a * b) % 3 - c) % 3;
        let su3 = 9 * ai + 3 * bi + ci;

        Self {
            u1,
            su2,
            su3,
            chirality: -self.chirality,
        }
    }

    /// Group commutator [g, h] = g * h * g^-1 * h^-1 (measures non-abelian curvature/braiding)
    #[inline]
    pub fn commutator(self, rhs: Self) -> Self {
        self.mul(rhs).mul(self.inv()).mul(rhs.inv())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GaugeCouplingMode {
    /// Pure Wolfram/Gorard topological rewriting (gauge registers ignored)
    PureTopological,
    /// Conserves total U(1)xSU(2)xSU(3) flux across rewrites and excites non-abelian commutators on loops
    ConservativeYangMills,
    /// Couples SU(2)_L non-abelian transitions selectively to left-handed (chirality = -1) causal cones
    ChiralElectroweakStrong,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RewriteRule {
    pub name: String,
    pub lhs: Vec<Vec<u32>>,
    pub rhs: Vec<Vec<u32>>,
    pub coupling: GaugeCouplingMode,
    pub num_lhs_vars: u32,
    pub num_total_vars: u32,
}

impl RewriteRule {
    pub fn new(
        name: impl Into<String>,
        lhs: Vec<Vec<u32>>,
        rhs: Vec<Vec<u32>>,
        coupling: GaugeCouplingMode,
    ) -> Self {
        let num_lhs_vars = lhs
            .iter()
            .flat_map(|e| e.iter().copied())
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        let max_rhs = rhs
            .iter()
            .flat_map(|e| e.iter().copied())
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        let num_total_vars = num_lhs_vars.max(max_rhs);
        Self {
            name: name.into(),
            lhs,
            rhs,
            coupling,
            num_lhs_vars,
            num_total_vars,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hyperedge {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub gauge: GaugeRegister,
    pub birth_step: u32,
    pub creator_event: u32,
    pub alive: bool,
}

/// Arena-backed dynamic ordered hypergraph with O(1) active-edge iteration and incremental vertex adjacency.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hypergraph {
    pub edges: Vec<Hyperedge>,
    pub alive_edge_ids: Vec<u32>,
    pub alive_pos: Vec<u32>,
    pub vertex_adj: Vec<Vec<u32>>,
    pub next_vertex_id: u32,
    pub decorated: bool,
    pub step: u32,
}

impl Hypergraph {
    pub fn new(decorated: bool) -> Self {
        Self {
            edges: Vec::new(),
            alive_edge_ids: Vec::new(),
            alive_pos: Vec::new(),
            vertex_adj: Vec::new(),
            next_vertex_id: 0,
            decorated,
            step: 0,
        }
    }

    pub fn from_seed(seed_edges: &[Vec<u32>], seed_gauges: Option<&[GaugeRegister]>, decorated: bool) -> Self {
        let mut hg = Self::new(decorated);
        for (idx, nodes) in seed_edges.iter().enumerate() {
            let g = seed_gauges
                .and_then(|gs| gs.get(idx).copied())
                .unwrap_or_else(GaugeRegister::identity);
            hg.add_edge(nodes.clone(), g, 0, u32::MAX);
        }
        hg
    }

    #[inline]
    pub fn alloc_vertex(&mut self) -> u32 {
        let v = self.next_vertex_id;
        self.next_vertex_id += 1;
        if self.vertex_adj.len() <= v as usize {
            self.vertex_adj.resize((v + 1) as usize, Vec::new());
        }
        v
    }

    #[inline]
    pub fn ensure_vertex(&mut self, v: u32) {
        if v >= self.next_vertex_id {
            self.next_vertex_id = v + 1;
        }
        if self.vertex_adj.len() <= v as usize {
            self.vertex_adj.resize((v + 1) as usize, Vec::new());
        }
    }

    pub fn add_edge(
        &mut self,
        nodes: Vec<u32>,
        gauge: GaugeRegister,
        birth_step: u32,
        creator_event: u32,
    ) -> u32 {
        for &v in &nodes {
            self.ensure_vertex(v);
        }
        let id = self.edges.len() as u32;
        let pos = self.alive_edge_ids.len() as u32;
        self.edges.push(Hyperedge {
            id,
            nodes: nodes.clone(),
            gauge: if self.decorated {
                gauge
            } else {
                GaugeRegister::identity()
            },
            birth_step,
            creator_event,
            alive: true,
        });
        self.alive_edge_ids.push(id);
        self.alive_pos.push(pos);

        // Deduplicate vertex occurrences within a self-loop hyperedge when indexing vertex_adj
        let mut seen = Vec::with_capacity(nodes.len());
        for &v in &nodes {
            if !seen.contains(&v) {
                seen.push(v);
                self.vertex_adj[v as usize].push(id);
            }
        }
        id
    }

    pub fn remove_edge(&mut self, edge_id: u32) {
        let idx = edge_id as usize;
        if idx >= self.edges.len() || !self.edges[idx].alive {
            return;
        }
        self.edges[idx].alive = false;

        // Swap-remove from alive_edge_ids in O(1)
        let pos = self.alive_pos[idx] as usize;
        let last_edge_id = *self.alive_edge_ids.last().unwrap();
        self.alive_edge_ids.swap_remove(pos);
        if (edge_id as usize) != (last_edge_id as usize) {
            self.alive_pos[last_edge_id as usize] = pos as u32;
        }

        // Remove from vertex_adj lists
        let nodes = self.edges[idx].nodes.clone();
        for v in nodes {
            if let Some(adj) = self.vertex_adj.get_mut(v as usize) {
                if let Some(p) = adj.iter().position(|&eid| eid == edge_id) {
                    adj.swap_remove(p);
                }
            }
        }
    }

    #[inline]
    pub fn num_alive_edges(&self) -> usize {
        self.alive_edge_ids.len()
    }

    pub fn active_vertices(&self) -> Vec<u32> {
        let mut verts: Vec<u32> = self
            .vertex_adj
            .iter()
            .enumerate()
            .filter_map(|(v, adj)| if !adj.is_empty() { Some(v as u32) } else { None })
            .collect();
        verts.sort_unstable();
        verts
    }

    pub fn num_active_vertices(&self) -> usize {
        self.vertex_adj.iter().filter(|adj| !adj.is_empty()).count()
    }

    pub fn active_edges_snapshot(&self) -> Vec<(Vec<u32>, GaugeRegister)> {
        self.alive_edge_ids
            .iter()
            .map(|&eid| {
                let e = &self.edges[eid as usize];
                (e.nodes.clone(), e.gauge)
            })
            .collect()
    }
}
