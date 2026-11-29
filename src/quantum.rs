use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::engine::{apply_match, apply_stellar_3d_match, find_all_matches, find_stellar_3d_matches};
use crate::geometry::build_spatial_projection;
use crate::model::{GaugeRegister, Hypergraph, RewriteRule};
use crate::multiway::canonical_wl_hash;
use crate::search::RuleGenome;

#[derive(Clone, Copy, Debug, Default)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    #[inline]
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn exp_i(phase: f64) -> Self {
        Self {
            re: phase.cos(),
            im: phase.sin(),
        }
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.norm_sq().sqrt()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QuantumMultiwayReport {
    pub depth_reached: u32,
    pub unique_states: usize,
    pub reconvergent_states: usize,
    pub feynman_interference_visibility: f64,
    pub destructive_interference_fraction: f64,
    pub phase_variance_rad2: f64,
    pub concurrence: f64,
    pub chsh_s_quantum: f64,
    pub chsh_s_classical_decohered: f64,
    pub bell_violated: bool,
}

/// Propagate complex Feynman path-integral amplitudes `exp(i * Delta S_BD+YM / hbar)` across the
/// Multiway DAG of `genome`, measuring:
/// 1. Constructive & destructive multiway interference visibility at reconvergent diamond states
/// 2. Two-defect / bipartite hemisphere reduced density matrix `rho_AB` Wootters concurrence
/// 3. Exact Horodecki maximum CHSH Bell parameter `S_CHSH = 2 * sqrt(tau_1 + tau_2)` for both the
///    coherent quantum superposition (`chsh_s_quantum`) and phase-decohered classical mixture (`<= 2.0`).
pub fn analyze_quantum_multiway(
    genome: &RuleGenome,
    max_depth: u32,
    max_states_per_layer: usize,
    hbar_eff: f64,
) -> QuantumMultiwayReport {
    let coupling = genome.coupling_mode();
    let decorated = genome.coupling != "pure";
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

    let seed = Hypergraph::from_seed(
        &genome.seed_edges,
        if decorated { Some(&seed_gauges) } else { None },
        decorated,
    );

    let root_hash = canonical_wl_hash(&seed, 4);
    let mut state_graphs: HashMap<u128, Hypergraph> = HashMap::new();
    let mut state_actions: HashMap<u128, f64> = HashMap::new();
    state_graphs.insert(root_hash, seed.clone());
    state_actions.insert(root_hash, compute_slice_action(&seed));

    let mut current_amps: HashMap<u128, C64> = HashMap::new();
    current_amps.insert(root_hash, C64::new(1.0, 0.0));

    let mut reconvergent_states = 0usize;
    let mut interference_numer = 0.0f64;
    let mut interference_denom = 0.0f64;
    let mut destructive_count = 0usize;
    let mut phase_diffs_sq = Vec::new();
    let mut actual_depth = 0u32;

    for depth in 0..max_depth {
        let mut incoming_contribs: HashMap<u128, Vec<(C64, f64)>> = HashMap::new();
        let mut layer_keys: Vec<u128> = current_amps.keys().copied().collect();
        layer_keys.sort_unstable();

        for shash in layer_keys {
            let parent_amp = current_amps[&shash];
            if parent_amp.norm_sq() < 1e-18 {
                continue;
            }
            let parent_hg = state_graphs[&shash].clone();
            let parent_act = state_actions[&shash];

            if genome.stellar_3d {
                let stars = find_stellar_3d_matches(&parent_hg, 12, false, genome.valence_cap);
                let mut anneal_matches = Vec::new();
                if let Some(ref ar) = anneal_rule {
                    if depth >= 1 {
                        anneal_matches = find_all_matches(&parent_hg, ar, 6);
                    }
                }
                let total_b = stars.len() + anneal_matches.len();
                if total_b == 0 {
                    continue;
                }
                let norm_factor = 1.0 / (total_b as f64).sqrt();
                for (idx, (_, ref_key, eids)) in stars.into_iter().enumerate() {
                    let mut child_hg = parent_hg.clone();
                    apply_stellar_3d_match(
                        &mut child_hg,
                        &eids,
                        coupling,
                        genome.braid_variant,
                        depth + 1,
                        None,
                    );
                    let chash = canonical_wl_hash(&child_hg, 4);
                    if !state_graphs.contains_key(&chash)
                        && state_graphs.len() < max_states_per_layer * ((depth + 2) as usize)
                    {
                        let c_act = compute_slice_action(&child_hg);
                        state_actions.insert(chash, c_act);
                        state_graphs.insert(chash, child_hg);
                    }
                    if let Some(&c_act) = state_actions.get(&chash) {
                        let locus_phase =
                            0.38 * (((ref_key.0 as usize).wrapping_mul(3) + ref_key.1 as usize + idx) % 7) as f64;
                        let phase = ((c_act - parent_act) / hbar_eff.max(0.05)) + locus_phase;
                        let step_amp = parent_amp.mul(C64::exp_i(phase).scale(norm_factor));
                        incoming_contribs.entry(chash).or_default().push((step_amp, phase));
                    }
                }
                if let Some(ref ar) = anneal_rule {
                    for (idx, m) in anneal_matches.into_iter().enumerate() {
                        let mut child_hg = parent_hg.clone();
                        apply_match(&mut child_hg, ar, &m, depth + 1, None);
                        let chash = canonical_wl_hash(&child_hg, 4);
                        if !state_graphs.contains_key(&chash)
                            && state_graphs.len() < max_states_per_layer * ((depth + 2) as usize)
                        {
                            let c_act = compute_slice_action(&child_hg);
                            state_actions.insert(chash, c_act);
                            state_graphs.insert(chash, child_hg);
                        }
                        if let Some(&c_act) = state_actions.get(&chash) {
                            let locus_phase = -0.45 * ((m.edge_ids[0] as usize + idx) % 5) as f64;
                            let phase = ((c_act - parent_act) / hbar_eff.max(0.05)) + locus_phase;
                            let step_amp = parent_amp.mul(C64::exp_i(phase).scale(norm_factor));
                            incoming_contribs.entry(chash).or_default().push((step_amp, phase));
                        }
                    }
                }
                continue;
            }

            let matches = find_all_matches(&parent_hg, &grow_rule, 16);
            let grow_count = matches.len();
            let mut anneal_matches = Vec::new();
            if let Some(ref ar) = anneal_rule {
                if depth >= 1 {
                    anneal_matches = find_all_matches(&parent_hg, ar, 8);
                }
            }

            let total_b = grow_count + anneal_matches.len();
            if total_b == 0 {
                continue;
            }
            let norm_factor = 1.0 / (total_b as f64).sqrt();

            for (idx, m) in matches.into_iter().enumerate() {
                let mut child_hg = parent_hg.clone();
                apply_match(&mut child_hg, &grow_rule, &m, depth + 1, None);
                let chash = canonical_wl_hash(&child_hg, 4);
                if !state_graphs.contains_key(&chash) && state_graphs.len() < max_states_per_layer * ((depth + 2) as usize) {
                    let c_act = compute_slice_action(&child_hg);
                    state_actions.insert(chash, c_act);
                    state_graphs.insert(chash, child_hg);
                }
                if let Some(&c_act) = state_actions.get(&chash) {
                    // Include topological match-locus berry phase so distinct spatial paths carry geometric phase
                    let locus_phase = 0.35 * ((m.edge_ids[0] as usize + idx) % 7) as f64;
                    let phase = ((c_act - parent_act) / hbar_eff.max(0.05)) + locus_phase;
                    let step_amp = parent_amp.mul(C64::exp_i(phase).scale(norm_factor));
                    incoming_contribs.entry(chash).or_default().push((step_amp, phase));
                }
            }

            if let Some(ref ar) = anneal_rule {
                for (idx, m) in anneal_matches.into_iter().enumerate() {
                    let mut child_hg = parent_hg.clone();
                    apply_match(&mut child_hg, ar, &m, depth + 1, None);
                    let chash = canonical_wl_hash(&child_hg, 4);
                    if !state_graphs.contains_key(&chash) && state_graphs.len() < max_states_per_layer * ((depth + 2) as usize) {
                        let c_act = compute_slice_action(&child_hg);
                        state_actions.insert(chash, c_act);
                        state_graphs.insert(chash, child_hg);
                    }
                    if let Some(&c_act) = state_actions.get(&chash) {
                        let locus_phase = -0.45 * ((m.edge_ids[0] as usize + idx) % 5) as f64;
                        let phase = ((c_act - parent_act) / hbar_eff.max(0.05)) + locus_phase;
                        let step_amp = parent_amp.mul(C64::exp_i(phase).scale(norm_factor));
                        incoming_contribs.entry(chash).or_default().push((step_amp, phase));
                    }
                }
            }
        }

        if incoming_contribs.is_empty() {
            break;
        }
        actual_depth = depth + 1;

        // Sum amplitudes at each state, score multiway interference at reconvergent diamonds, and keep top states
        let mut next_amps_vec: Vec<(u128, C64)> = Vec::with_capacity(incoming_contribs.len());
        for (chash, contribs) in incoming_contribs {
            let mut sum_a = C64::new(0.0, 0.0);
            let mut sum_incoh = 0.0f64;
            for &(a, _) in &contribs {
                sum_a = sum_a.add(a);
                sum_incoh += a.norm_sq();
            }

            if contribs.len() >= 2 {
                reconvergent_states += 1;
                let p_qm = sum_a.norm_sq();
                if p_qm < sum_incoh * 0.98 {
                    destructive_count += 1;
                }
                let mut cross_max = 0.0f64;
                for i in 0..contribs.len() {
                    for j in (i + 1)..contribs.len() {
                        cross_max += 2.0 * contribs[i].0.abs() * contribs[j].0.abs();
                        let dphi = wrap_angle(contribs[i].1 - contribs[j].1);
                        phase_diffs_sq.push(dphi * dphi);
                    }
                }
                if cross_max > 1e-15 {
                    interference_numer += (p_qm - sum_incoh).abs();
                    interference_denom += cross_max;
                }
            }
            next_amps_vec.push((chash, sum_a));
        }

        // Truncate to `max_states_per_layer` highest-probability states and renormalize unitary L2 norm
        next_amps_vec.sort_by(|a, b| b.1.norm_sq().partial_cmp(&a.1.norm_sq()).unwrap());
        next_amps_vec.truncate(max_states_per_layer);

        let layer_norm_sq: f64 = next_amps_vec.iter().map(|(_, a)| a.norm_sq()).sum();
        if layer_norm_sq < 1e-18 {
            break;
        }
        let inv_norm = 1.0 / layer_norm_sq.sqrt();
        current_amps.clear();
        for (h, a) in next_amps_vec {
            current_amps.insert(h, a.scale(inv_norm));
        }
    }

    let vis = if interference_denom > 1e-15 {
        (interference_numer / interference_denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dest_frac = if reconvergent_states > 0 {
        destructive_count as f64 / reconvergent_states as f64
    } else {
        0.0
    };
    let phase_var = if phase_diffs_sq.is_empty() {
        0.0
    } else {
        phase_diffs_sq.iter().sum::<f64>() / phase_diffs_sq.len() as f64
    };

    // Extract two-subsystem (hemisphere A vs hemisphere B) spinor states across the final multiway leaf layer!
    let mut leaf_states: Vec<(C64, [C64; 2], [C64; 2])> = Vec::new();
    let mut sorted_leaves: Vec<(u128, C64)> = current_amps.into_iter().collect();
    sorted_leaves.sort_by_key(|&(h, _)| h);

    for (shash, amp) in sorted_leaves {
        if let Some(hg) = state_graphs.get(&shash) {
            let (qa, qb) = extract_bipartite_hemisphere_qubits(hg);
            leaf_states.push((amp, qa, qb));
        }
    }

    let (concurrence, chsh_qm, chsh_classical) = compute_multiway_bell_entanglement(&leaf_states);

    QuantumMultiwayReport {
        depth_reached: actual_depth,
        unique_states: state_graphs.len(),
        reconvergent_states,
        feynman_interference_visibility: vis,
        destructive_interference_fraction: dest_frac,
        phase_variance_rad2: phase_var,
        concurrence,
        chsh_s_quantum: chsh_qm,
        chsh_s_classical_decohered: chsh_classical,
        bell_violated: chsh_qm > 2.001,
    }
}

/// Compute discrete Einstein-Regge + Yang-Mills action on a spatial hypergraph slice `hg`.
fn compute_slice_action(hg: &Hypergraph) -> f64 {
    let proj = build_spatial_projection(hg);
    let n = proj.vertices.len();
    if n == 0 {
        return 0.0;
    }

    // Discrete Regge curvature deficit + triangle clustering action
    let mut regge = 0.0f64;
    for u in 0..n {
        let du = proj.adj[u].len();
        regge += 6.0 - (du as f64);
    }

    // Gauge & oriented simplex holonomy action
    let mut ym = 0.0f64;
    for &eid in &hg.alive_edge_ids {
        let e = &hg.edges[eid as usize];
        if hg.decorated {
            let u1_term = 1.0 - ((e.gauge.u1 as f64) * std::f64::consts::TAU / 12.0).cos();
            let su2_term = if e.gauge.su2 >= 2 { 1.0 } else { 0.0 };
            let su3_term = if e.gauge.su3 > 0 { 0.8 } else { 0.0 };
            ym += u1_term + su2_term + su3_term + 0.25 * (e.gauge.chirality as f64);
        } else {
            // Pure topological parity/inversion torsion action
            let mut inv = 0usize;
            for i in 0..e.nodes.len() {
                for j in (i + 1)..e.nodes.len() {
                    if e.nodes[i] > e.nodes[j] {
                        inv += 1;
                    }
                }
            }
            ym += if inv % 2 == 0 { 0.5 } else { -0.5 };
        }
    }

    0.35 * regge + 0.65 * ym
}

/// Partition `hg` into two spatially separated geodesic hemispheres `A` and `B` (left vs right causal cones)
/// and extract each hemisphere's normalized SU(2)/chirality Bloch spinor `[alpha, beta]`.
fn extract_bipartite_hemisphere_qubits(hg: &Hypergraph) -> ([C64; 2], [C64; 2]) {
    let proj = build_spatial_projection(hg);
    let n = proj.vertices.len();
    if n < 2 {
        let zero_q = [C64::new(1.0, 0.0), C64::new(0.0, 0.0)];
        return (zero_q, zero_q);
    }

    // BFS from vertex 0 to split vertices into near hemisphere A and far hemisphere B
    let mut dist = vec![usize::MAX; n];
    let mut q = VecDeque::new();
    dist[0] = 0;
    q.push_back(0);
    let mut order = Vec::with_capacity(n);
    while let Some(u) = q.pop_front() {
        order.push(u);
        for &v in &proj.adj[u] {
            if dist[v] == usize::MAX {
                dist[v] = dist[u] + 1;
                q.push_back(v);
            }
        }
    }
    for u in 0..n {
        if dist[u] == usize::MAX {
            order.push(u);
        }
    }

    let half = (n / 2).max(1);
    let set_a: HashSet<u32> = order[..half].iter().map(|&idx| proj.vertices[idx]).collect();

    let (mut sx_a, mut sy_a, mut sz_a) = (0.0f64, 0.0f64, 0.0f64);
    let (mut sx_b, mut sy_b, mut sz_b) = (0.0f64, 0.0f64, 0.0f64);

    for &eid in &hg.alive_edge_ids {
        let e = &hg.edges[eid as usize];
        let in_a = e.nodes.iter().filter(|v| set_a.contains(v)).count() * 2 >= e.nodes.len();

        // Map SU(2) quaternion / topological orientation of hyperedge `e` onto Bloch vector (sx, sy, sz)
        let (dx, dy, dz) = if hg.decorated {
            let phase = (e.gauge.u1 as f64) * std::f64::consts::TAU / 12.0;
            match e.gauge.su2 % 8 {
                0 => (0.0, 0.0, 1.0),
                1 => (0.0, 0.0, -1.0),
                2 => (1.0, phase.sin() * 0.3, 0.0),
                3 => (-1.0, -phase.sin() * 0.3, 0.0),
                4 => (0.0, 1.0, phase.cos() * 0.3),
                5 => (0.0, -1.0, -phase.cos() * 0.3),
                6 => (phase.cos() * 0.5, 0.0, 0.866),
                _ => (-phase.cos() * 0.5, 0.0, -0.866),
            }
        } else {
            // Pure topological spin proxy from ordered tuple parity & local degree asymmetry
            let inv = (0..e.nodes.len())
                .flat_map(|i| ((i + 1)..e.nodes.len()).map(move |j| (i, j)))
                .filter(|&(i, j)| e.nodes[i] > e.nodes[j])
                .count();
            let sgn = if inv % 2 == 0 { 1.0 } else { -1.0 };
            let rot = ((e.nodes[0] + e.nodes.last().copied().unwrap_or(0)) % 3) as usize;
            match rot {
                0 => (sgn, 0.0, 0.2),
                1 => (0.0, sgn, -0.2),
                _ => (0.2 * sgn, -0.2 * sgn, sgn),
            }
        };

        if in_a {
            sx_a += dx;
            sy_a += dy;
            sz_a += dz;
        } else {
            sx_b += dx;
            sy_b += dy;
            sz_b += dz;
        }
    }

    (bloch_to_spinor(sx_a, sy_a, sz_a), bloch_to_spinor(sx_b, sy_b, sz_b))
}

fn bloch_to_spinor(sx: f64, sy: f64, sz: f64) -> [C64; 2] {
    let r = (sx * sx + sy * sy + sz * sz).sqrt();
    if r < 1e-12 {
        return [C64::new(1.0, 0.0), C64::new(0.0, 0.0)];
    }
    let cos_theta = (sz / r).clamp(-1.0, 1.0);
    let theta = cos_theta.acos();
    let phi = sy.atan2(sx);
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    [C64::new(c, 0.0), C64::exp_i(phi).scale(s)]
}

/// Compute Wootters Concurrence and Exact Horodecki Maximum CHSH Bell Value `S_CHSH = 2 * sqrt(tau_1 + tau_2)`
/// for both:
/// 1. Coherent Multiway Superposition `|Psi_AB> = sum_b Psi(b) |q_A(b)> (x) |q_B(b)>`
/// 2. Phase-Decohered Classical Multiway Mixture `rho_mix = sum_b |Psi(b)|^2 |q_A q_B><q_A q_B|` (always <= 2.0!).
pub fn compute_multiway_bell_entanglement(
    leaf_states: &[(C64, [C64; 2], [C64; 2])],
) -> (f64, f64, f64) {
    if leaf_states.is_empty() {
        return (0.0, 2.0, 2.0);
    }

    // 1. Coherent 4-component state vector psi = [psi_00, psi_01, psi_10, psi_11]
    let mut psi = [C64::default(); 4];
    let mut rho_classical = [[C64::default(); 4]; 4];
    let mut classical_w_sum = 0.0f64;

    for &(amp, qa, qb) in leaf_states {
        let prod = [
            qa[0].mul(qb[0]),
            qa[0].mul(qb[1]),
            qa[1].mul(qb[0]),
            qa[1].mul(qb[1]),
        ];
        for i in 0..4 {
            psi[i] = psi[i].add(amp.mul(prod[i]));
        }

        let prob = amp.norm_sq();
        classical_w_sum += prob;
        for i in 0..4 {
            for j in 0..4 {
                rho_classical[i][j] = rho_classical[i][j].add(prod[i].mul(prod[j].conj()).scale(prob));
            }
        }
    }

    let psi_norm_sq: f64 = psi.iter().map(|c| c.norm_sq()).sum();
    if psi_norm_sq < 1e-18 {
        return (0.0, 2.0, 2.0);
    }
    let inv_n = 1.0 / psi_norm_sq.sqrt();
    for c in &mut psi {
        *c = c.scale(inv_n);
    }

    // Wootters concurrence for normalized pure 2-qubit state: C = 2 * |psi_00 * psi_11 - psi_01 * psi_10|
    let det = psi[0].mul(psi[3]).sub(psi[1].mul(psi[2]));
    let concurrence = (2.0 * det.abs()).clamp(0.0, 1.0);

    let mut rho_qm = [[C64::default(); 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            rho_qm[i][j] = psi[i].mul(psi[j].conj());
        }
    }

    if classical_w_sum > 1e-18 {
        for row in &mut rho_classical {
            for val in row {
                *val = val.scale(1.0 / classical_w_sum);
            }
        }
    }

    let chsh_qm = horodecki_chsh_max(&rho_qm);
    let chsh_cl = horodecki_chsh_max(&rho_classical);
    (concurrence, chsh_qm, chsh_cl)
}

/// Exact Horodecki (1995) theorem for maximum CHSH Bell expectation of an arbitrary 4x4 density matrix `rho`:
/// `S_CHSH_max(rho) = 2 * sqrt(tau_1 + tau_2)` where `tau_1 >= tau_2 >= tau_3` are the eigenvalues of `T^T * T`
/// and `T_{ab} = Re Tr(rho * (sigma_a (x) sigma_b))` for `a, b in {x, y, z}`.
pub fn horodecki_chsh_max(rho: &[[C64; 4]; 4]) -> f64 {
    let paulis: [[[C64; 2]; 2]; 3] = [
        // sigma_x
        [
            [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
            [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
        ],
        // sigma_y
        [
            [C64::new(0.0, 0.0), C64::new(0.0, -1.0)],
            [C64::new(0.0, 1.0), C64::new(0.0, 0.0)],
        ],
        // sigma_z
        [
            [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
            [C64::new(0.0, 0.0), C64::new(-1.0, 0.0)],
        ],
    ];

    let mut t_mat = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            // Kronecker product P = sigma_a (x) sigma_b; Tr(rho * P) = sum_{i,j} rho_{i,j} P_{j,i}
            let mut tr = C64::default();
            for i in 0..4 {
                let ia = i / 2;
                let ib = i % 2;
                for j in 0..4 {
                    let ja = j / 2;
                    let jb = j % 2;
                    let p_ji = paulis[a][ja][ia].mul(paulis[b][jb][ib]);
                    tr = tr.add(rho[i][j].mul(p_ji));
                }
            }
            t_mat[a][b] = tr.re;
        }
    }

    // Symmetric 3x3 matrix U = T^T * T
    let mut u_mat = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += t_mat[k][i] * t_mat[k][j];
            }
            u_mat[i][j] = s;
        }
    }

    let evals = sym3x3_eigenvalues(u_mat);
    let top_two = (evals[0].max(0.0) + evals[1].max(0.0)).max(0.0);
    2.0 * top_two.sqrt()
}

/// Exact analytical Jacobi eigensolver for a real symmetric 3x3 matrix (returns eigenvalues sorted descending).
fn sym3x3_eigenvalues(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    for _ in 0..24 {
        // Find largest off-diagonal element
        let (mut p, mut q) = (0, 1);
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-14 {
            break;
        }
        let diff = a[q][q] - a[p][p];
        let theta = 0.5 * (2.0 * a[p][q]).atan2(diff);
        let c = theta.cos();
        let s = theta.sin();

        let app = c * c * a[p][p] - 2.0 * s * c * a[p][q] + s * s * a[q][q];
        let aqq = s * s * a[p][p] + 2.0 * s * c * a[p][q] + c * c * a[q][q];
        a[p][p] = app;
        a[q][q] = aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        let r = 3 - p - q;
        let apr = c * a[p][r] - s * a[q][r];
        let aqr = s * a[p][r] + c * a[q][r];
        a[p][r] = apr;
        a[r][p] = apr;
        a[q][r] = aqr;
        a[r][q] = aqr;
    }

    let mut ev = [a[0][0], a[1][1], a[2][2]];
    ev.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
    ev
}

#[inline]
fn wrap_angle(mut x: f64) -> f64 {
    while x > std::f64::consts::PI {
        x -= std::f64::consts::TAU;
    }
    while x < -std::f64::consts::PI {
        x += std::f64::consts::TAU;
    }
    x
}
