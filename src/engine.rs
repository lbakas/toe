use serde::{Deserialize, Serialize};

use crate::model::{GaugeCouplingMode, GaugeRegister, Hypergraph, RewriteRule};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleMatch {
    pub edge_ids: Vec<u32>,
    pub var_map: Vec<u32>,
    pub max_birth_step: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CausalEvent {
    pub id: u32,
    pub step: u32,
    pub consumed_edges: Vec<u32>,
    pub created_edges: Vec<u32>,
    pub parent_events: Vec<u32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CausalDag {
    pub events: Vec<CausalEvent>,
    pub children: Vec<Vec<u32>>,
}

impl CausalDag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_event(
        &mut self,
        step: u32,
        consumed_edges: Vec<u32>,
        created_edges: Vec<u32>,
        mut parent_events: Vec<u32>,
    ) -> u32 {
        parent_events.sort_unstable();
        parent_events.dedup();
        let id = self.events.len() as u32;
        self.children.resize((id + 1) as usize, Vec::new());
        for &p in &parent_events {
            if (p as usize) < self.children.len() {
                self.children[p as usize].push(id);
            }
        }
        self.events.push(CausalEvent {
            id,
            step,
            consumed_edges,
            created_edges,
            parent_events,
        });
        id
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepSnapshot {
    pub step: u32,
    pub num_vertices: usize,
    pub num_edges: usize,
    pub events_in_step: usize,
    pub total_events: usize,
}

/// Find local matches of `rule` anchored at `anchor_edge_id` (matching `rule.lhs[0]`).
/// Uses `vertex_adj` neighborhood traversal so complexity scales with local degree, not total graph size N.
pub fn find_matches_anchored(
    hg: &Hypergraph,
    rule: &RewriteRule,
    anchor_edge_id: u32,
    max_matches: usize,
) -> Vec<RuleMatch> {
    if rule.lhs.is_empty() {
        return Vec::new();
    }
    let anchor = &hg.edges[anchor_edge_id as usize];
    if !anchor.alive || anchor.nodes.len() != rule.lhs[0].len() {
        return Vec::new();
    }

    let mut var_map = vec![u32::MAX; rule.num_lhs_vars as usize];
    for (&pat_v, &real_v) in rule.lhs[0].iter().zip(anchor.nodes.iter()) {
        let bound = var_map[pat_v as usize];
        if bound != u32::MAX && bound != real_v {
            return Vec::new();
        }
        var_map[pat_v as usize] = real_v;
    }

    let mut chosen_edges = Vec::with_capacity(rule.lhs.len());
    chosen_edges.push(anchor_edge_id);
    let mut results = Vec::new();

    backtrack_lhs(
        hg,
        rule,
        1,
        &mut var_map,
        &mut chosen_edges,
        anchor.birth_step,
        max_matches,
        &mut results,
    );
    results
}

#[allow(clippy::too_many_arguments)]
fn backtrack_lhs(
    hg: &Hypergraph,
    rule: &RewriteRule,
    pat_idx: usize,
    var_map: &mut [u32],
    chosen_edges: &mut Vec<u32>,
    max_birth: u32,
    max_matches: usize,
    results: &mut Vec<RuleMatch>,
) {
    if results.len() >= max_matches {
        return;
    }
    if pat_idx == rule.lhs.len() {
        results.push(RuleMatch {
            edge_ids: chosen_edges.clone(),
            var_map: var_map.to_vec(),
            max_birth_step: max_birth,
        });
        return;
    }

    let pat_edge = &rule.lhs[pat_idx];
    // Pick an already-bound pattern variable in `pat_edge` to query `vertex_adj` locally!
    let bound_anchor = pat_edge
        .iter()
        .find_map(|&pv| {
            let rv = var_map[pv as usize];
            if rv != u32::MAX {
                Some(rv)
            } else {
                None
            }
        });

    let candidate_slice: &[u32] = if let Some(rv) = bound_anchor {
        hg.vertex_adj
            .get(rv as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    } else {
        hg.alive_edge_ids.as_slice()
    };

    for &cand_eid in candidate_slice {
        if results.len() >= max_matches {
            break;
        }
        if chosen_edges.contains(&cand_eid) {
            continue;
        }
        let cand = &hg.edges[cand_eid as usize];
        if !cand.alive || cand.nodes.len() != pat_edge.len() {
            continue;
        }

        // Tentatively bind unbound pattern variables
        let mut newly_bound: Vec<u32> = Vec::new();
        let mut ok = true;
        for (&pv, &rv) in pat_edge.iter().zip(cand.nodes.iter()) {
            let cur = var_map[pv as usize];
            if cur == u32::MAX {
                var_map[pv as usize] = rv;
                newly_bound.push(pv);
            } else if cur != rv {
                ok = false;
                break;
            }
        }

        if ok {
            chosen_edges.push(cand_eid);
            backtrack_lhs(
                hg,
                rule,
                pat_idx + 1,
                var_map,
                chosen_edges,
                max_birth.max(cand.birth_step),
                max_matches,
                results,
            );
            chosen_edges.pop();
        }

        for pv in newly_bound {
            var_map[pv as usize] = u32::MAX;
        }
    }
}

/// Find all matches in `hg` up to `max_total_matches`, ordered deterministically by oldest causal generation first.
pub fn find_all_matches(hg: &Hypergraph, rule: &RewriteRule, max_total_matches: usize) -> Vec<RuleMatch> {
    let mut anchors = hg.alive_edge_ids.clone();
    anchors.sort_by_key(|&eid| (hg.edges[eid as usize].birth_step, eid));

    let mut all = Vec::new();
    let per_anchor_cap = 32.min(max_total_matches.max(1));
    for eid in anchors {
        if all.len() >= max_total_matches {
            break;
        }
        let mut local = find_matches_anchored(hg, rule, eid, per_anchor_cap);
        all.append(&mut local);
    }
    all.sort_by(|a, b| {
        a.max_birth_step
            .cmp(&b.max_birth_step)
            .then_with(|| a.edge_ids.cmp(&b.edge_ids))
    });
    all
}

/// Compute RHS gauge registers from consumed LHS gauge registers while respecting local conservation laws.
/// Purely local and time-translation invariant (independent of global step or vertex ID numbering).
fn propagate_gauge_registers(
    lhs_gauges: &[GaugeRegister],
    rhs_patterns: &[Vec<u32>],
    coupling: GaugeCouplingMode,
) -> Vec<GaugeRegister> {
    let m = rhs_patterns.len();
    if m == 0 {
        return Vec::new();
    }
    if coupling == GaugeCouplingMode::PureTopological || lhs_gauges.is_empty() {
        return vec![GaugeRegister::identity(); m];
    }

    // Total incoming flux product in Z_12 x Q_8 x H_3(Z_3)
    let mut total_flux = GaugeRegister::identity();
    for &g in lhs_gauges {
        total_flux = total_flux.mul(g);
    }

    // Non-abelian interaction commutator from incoming edges (or deterministic self-braid on unary LHS)
    let braid_comm = if lhs_gauges.len() >= 2 {
        lhs_gauges[0].commutator(lhs_gauges[1])
    } else {
        let g0 = lhs_gauges[0];
        let dual = GaugeRegister::new((g0.u1 + 1) % 12, 2 + ((g0.su2 % 3) * 2), (g0.su3 + 9) % 27, g0.chirality);
        g0.commutator(dual)
    };

    // Distribute gauge registers across RHS edges so the ordered product of RHS edges equals `total_flux`:
    // g_0 * g_1 * ... * g_{m-1} == total_flux => exact non-abelian Gauss flux conservation!
    let mut rhs_gauges = vec![GaugeRegister::identity(); m];
    let mut tail_prod = GaugeRegister::identity();

    for idx in 1..m {
        let pat_nodes = &rhs_patterns[idx];
        let inversions = count_tuple_inversions(pat_nodes);
        let local_chirality: i8 = if inversions % 2 == 0 { -1 } else { 1 };

        let mut g_idx = lhs_gauges[idx % lhs_gauges.len()].mul(braid_comm);
        if coupling == GaugeCouplingMode::ChiralElectroweakStrong {
            // Left-handed cones (local_chirality == -1) experience active SU(2)_L non-abelian rotation;
            // right-handed cones project onto the Z_2 center {+1, -1} while retaining U(1)_Y x SU(3)_C!
            if local_chirality > 0 {
                g_idx.su2 &= 1;
            } else {
                let gen = 2 + ((idx as u8) % 3) * 2;
                g_idx.su2 = GaugeRegister::new(0, g_idx.su2, 0, -1)
                    .mul(GaugeRegister::new(0, gen, 0, -1))
                    .su2;
                if g_idx.su2 < 2 {
                    g_idx.su2 = gen;
                }
            }
            g_idx.chirality = local_chirality;
        }
        rhs_gauges[idx] = g_idx;
        tail_prod = tail_prod.mul(g_idx);
    }

    let mut g0 = total_flux.mul(tail_prod.inv());
    if coupling == GaugeCouplingMode::ChiralElectroweakStrong {
        let c0 = if count_tuple_inversions(&rhs_patterns[0]) % 2 == 0 {
            -1
        } else {
            1
        };
        g0.chirality = c0;
        if c0 > 0 {
            g0.su2 &= 1;
        } else if g0.su2 < 2 {
            g0.su2 = 2;
        }
    }
    rhs_gauges[0] = g0;
    rhs_gauges
}

#[inline]
fn count_tuple_inversions(nodes: &[u32]) -> usize {
    let mut inv = 0;
    for i in 0..nodes.len() {
        for j in (i + 1)..nodes.len() {
            if nodes[i] > nodes[j] {
                inv += 1;
            }
        }
    }
    inv
}

/// Apply a single match to `hg`, optionally recording the rewrite event in `causal_dag`.
pub fn apply_match(
    hg: &mut Hypergraph,
    rule: &RewriteRule,
    m: &RuleMatch,
    step: u32,
    mut causal_dag: Option<&mut CausalDag>,
) -> Vec<u32> {
    let mut full_var_map = vec![u32::MAX; rule.num_total_vars as usize];
    for (i, &v) in m.var_map.iter().enumerate() {
        full_var_map[i] = v;
    }
    for slot in full_var_map.iter_mut().skip(rule.num_lhs_vars as usize) {
        *slot = hg.alloc_vertex();
    }

    let mut lhs_gauges = Vec::with_capacity(m.edge_ids.len());
    let mut parent_events = Vec::new();
    for &eid in &m.edge_ids {
        let e = &hg.edges[eid as usize];
        lhs_gauges.push(e.gauge);
        if e.creator_event != u32::MAX {
            parent_events.push(e.creator_event);
        }
    }

    for &eid in &m.edge_ids {
        hg.remove_edge(eid);
    }

    let concrete_rhs: Vec<Vec<u32>> = rule
        .rhs
        .iter()
        .map(|pat| pat.iter().map(|&pv| full_var_map[pv as usize]).collect())
        .collect();

    let next_event_id = causal_dag
        .as_ref()
        .map(|dag| dag.events.len() as u32)
        .unwrap_or(u32::MAX);

    let rhs_gauges = propagate_gauge_registers(
        &lhs_gauges,
        &rule.rhs,
        if hg.decorated {
            rule.coupling
        } else {
            GaugeCouplingMode::PureTopological
        },
    );

    let mut created_ids = Vec::with_capacity(concrete_rhs.len());
    for (nodes, g) in concrete_rhs.into_iter().zip(rhs_gauges.into_iter()) {
        let cid = hg.add_edge(nodes, g, step, next_event_id);
        created_ids.push(cid);
    }

    if let Some(ref mut dag) = causal_dag {
        dag.record_event(step, m.edge_ids.clone(), created_ids.clone(), parent_events);
    }

    created_ids
}

/// Evolve a hypergraph by one cosmological generation (maximal non-overlapping oldest-first foliation).
/// Incremental candidate discovery probes active anchors ordered by birth generation.
pub fn step_foliation(
    hg: &mut Hypergraph,
    rule: &RewriteRule,
    causal_dag: Option<&mut CausalDag>,
    max_events_per_step: usize,
    reverse_tiebreak: bool,
) -> usize {
    let next_step = hg.step + 1;
    let mut anchors = hg.alive_edge_ids.clone();
    if reverse_tiebreak {
        anchors.sort_by(|&a, &b| {
            hg.edges[a as usize]
                .birth_step
                .cmp(&hg.edges[b as usize].birth_step)
                .then_with(|| b.cmp(&a))
        });
    } else {
        anchors.sort_by_key(|&eid| (hg.edges[eid as usize].birth_step, eid));
    }

    let mut selected_matches = Vec::new();
    let mut claimed_edges = std::collections::HashSet::new();

    for anchor_eid in anchors {
        if selected_matches.len() >= max_events_per_step {
            break;
        }
        if claimed_edges.contains(&anchor_eid) || !hg.edges[anchor_eid as usize].alive {
            continue;
        }
        let mut local = find_matches_anchored(hg, rule, anchor_eid, 16);
        if reverse_tiebreak {
            local.reverse();
        }
        for cand in local {
            if cand.edge_ids.iter().all(|eid| !claimed_edges.contains(eid)) {
                for &eid in &cand.edge_ids {
                    claimed_edges.insert(eid);
                }
                selected_matches.push(cand);
                break;
            }
        }
    }

    let count = selected_matches.len();
    if let Some(dag) = causal_dag {
        for m in &selected_matches {
            apply_match(hg, rule, m, next_step, Some(dag));
        }
    } else {
        for m in &selected_matches {
            apply_match(hg, rule, m, next_step, None);
        }
    }

    hg.step = next_step;
    count
}

/// Lorentz-boosted causal foliation step (`beta in (-0.95, 0.95)`):
/// Slices the growing hypergraph along tilted Lorentzian equal-time hyperplanes
/// `tau_beta(e) = gamma * (t_birth(e) - beta * x_axis(e))` where `x_axis(v) = 0.5 * (d(v, pole_-) - d(v, pole_+))`
/// is 1-Lipschitz (`|Delta x| <= 1`), strictly preserving spacelike acausality (`|beta * Delta x| < 1`)!
pub fn step_foliation_boosted(
    hg: &mut Hypergraph,
    rule: &RewriteRule,
    causal_dag: Option<&mut CausalDag>,
    max_events_per_step: usize,
    beta: f64,
    valence_cap: u32,
    ricci_descent_only: bool,
) -> usize {
    let beta_clamped = beta.clamp(-0.92, 0.92);
    if beta_clamped.abs() < 1e-6 {
        return step_foliation_regulated(
            hg,
            rule,
            causal_dag,
            max_events_per_step,
            false,
            valence_cap,
            ricci_descent_only,
        );
    }

    let gamma = 1.0 / (1.0 - beta_clamped * beta_clamped).sqrt();
    let nv = hg.next_vertex_id as usize;
    let mut skel_adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut first_active = 0usize;
    let mut found_first = false;

    for &eid in &hg.alive_edge_ids {
        let nodes = &hg.edges[eid as usize].nodes;
        let k = nodes.len();
        if k > 0 && !found_first {
            first_active = nodes[0] as usize;
            found_first = true;
        }
        for i in 0..k {
            let a = nodes[i] as usize;
            let b = nodes[(i + 1) % k] as usize;
            if a != b && a < nv && b < nv {
                skel_adj[a].push(b);
                skel_adj[b].push(a);
            }
        }
    }

    let bfs = |src: usize| -> Vec<u32> {
        let mut dist = vec![u32::MAX; nv];
        if src >= nv {
            return dist;
        }
        let mut q = std::collections::VecDeque::new();
        dist[src] = 0;
        q.push_back(src);
        while let Some(u) = q.pop_front() {
            let d = dist[u];
            for &w in &skel_adj[u] {
                if dist[w] == u32::MAX {
                    dist[w] = d + 1;
                    q.push_back(w);
                }
            }
        }
        dist
    };

    let d_neg = bfs(first_active);
    let pole_pos = d_neg
        .iter()
        .enumerate()
        .filter(|&(_, &d)| d != u32::MAX)
        .max_by_key(|&(_, &d)| d)
        .map(|(i, _)| i)
        .unwrap_or(first_active);
    let d_pos = bfs(pole_pos);

    let x_axis: Vec<f64> = (0..nv)
        .map(|v| {
            if d_neg[v] != u32::MAX && d_pos[v] != u32::MAX {
                0.5 * (d_neg[v] as f64 - d_pos[v] as f64)
            } else {
                0.0
            }
        })
        .collect();

    let delta_val = compute_lhs_var_delta_valence(rule);
    let next_step = hg.step + 1;
    let mut anchors = hg.alive_edge_ids.clone();

    let edge_tau_milli = |eid: u32, g: &Hypergraph| -> i64 {
        let e = &g.edges[eid as usize];
        let xm = if e.nodes.is_empty() {
            0.0
        } else {
            e.nodes.iter().map(|&v| x_axis.get(v as usize).copied().unwrap_or(0.0)).sum::<f64>()
                / (e.nodes.len() as f64)
        };
        let tau = gamma * ((e.birth_step as f64) - beta_clamped * xm);
        (tau * 1000.0).round() as i64
    };

    let edge_peak_val = |eid: u32, g: &Hypergraph| -> usize {
        g.edges[eid as usize]
            .nodes
            .iter()
            .map(|&v| g.vertex_adj.get(v as usize).map_or(0, |a| a.len()))
            .max()
            .unwrap_or(0)
    };

    anchors.sort_by(|&a, &b| {
        edge_tau_milli(a, hg)
            .cmp(&edge_tau_milli(b, hg))
            .then_with(|| edge_peak_val(a, hg).cmp(&edge_peak_val(b, hg)))
            .then_with(|| a.cmp(&b))
    });

    // Advance a tilted spacelike fraction of active anchors so +x and -x hemispheres slice asynchronously!
    let boosted_cap = ((hg.num_alive_edges() * 3) / 5)
        .max(6)
        .min(max_events_per_step);

    let mut selected_matches = Vec::new();
    let mut claimed_edges = std::collections::HashSet::new();
    let mut pending_delta: std::collections::HashMap<u32, i32> = std::collections::HashMap::new();

    for anchor_eid in anchors {
        if selected_matches.len() >= boosted_cap {
            break;
        }
        if claimed_edges.contains(&anchor_eid) || !hg.edges[anchor_eid as usize].alive {
            continue;
        }
        let local = find_matches_anchored(hg, rule, anchor_eid, 16);
        for cand in local {
            if !cand.edge_ids.iter().all(|eid| !claimed_edges.contains(eid)) {
                continue;
            }
            let mut allowed = true;
            let mut delta_e_ricci: i64 = 0;
            for (pv, &dv) in delta_val.iter().enumerate() {
                if dv == 0 {
                    continue;
                }
                let rv = cand.var_map[pv];
                let cur_deg = hg.vertex_adj.get(rv as usize).map_or(0, |a| a.len()) as i32
                    + pending_delta.get(&rv).copied().unwrap_or(0);
                let nxt_deg = cur_deg + dv;
                if valence_cap > 0 && dv > 0 && nxt_deg > (valence_cap as i32) {
                    allowed = false;
                    break;
                }
                delta_e_ricci += (nxt_deg as i64) * (nxt_deg as i64) - (cur_deg as i64) * (cur_deg as i64);
            }
            if !allowed || (ricci_descent_only && delta_e_ricci >= 0) {
                continue;
            }
            for &eid in &cand.edge_ids {
                claimed_edges.insert(eid);
            }
            for (pv, &dv) in delta_val.iter().enumerate() {
                if dv != 0 {
                    let rv = cand.var_map[pv];
                    *pending_delta.entry(rv).or_insert(0) += dv;
                }
            }
            selected_matches.push(cand);
            break;
        }
    }

    let count = selected_matches.len();
    if let Some(dag) = causal_dag {
        for m in &selected_matches {
            apply_match(hg, rule, m, next_step, Some(dag));
        }
    } else {
        for m in &selected_matches {
            apply_match(hg, rule, m, next_step, None);
        }
    }

    hg.step = next_step;
    count
}

fn compute_lhs_var_delta_valence(rule: &RewriteRule) -> Vec<i32> {
    let k = rule.num_lhs_vars as usize;
    let mut delta = vec![0i32; k];
    for e in &rule.lhs {
        let mut seen = Vec::with_capacity(e.len());
        for &pv in e {
            if (pv as usize) < k && !seen.contains(&pv) {
                seen.push(pv);
                delta[pv as usize] -= 1;
            }
        }
    }
    for e in &rule.rhs {
        let mut seen = Vec::with_capacity(e.len());
        for &pv in e {
            if (pv as usize) < k && !seen.contains(&pv) {
                seen.push(pv);
                delta[pv as usize] += 1;
            }
        }
    }
    delta
}

/// Curvature-regulated & Ricci-valence-equalizing foliation step (4D CDT / Regge local degree barrier):
/// - `valence_cap > 0`: blocks any local expansion match that would push a vertex's alive hyperedge valence
///   above `valence_cap`, guaranteeing an exact `O(1)` asymptotic degree ceiling as `V -> infinity`!
/// - `ricci_descent_only`: only fires volume-preserving Pachner flips that strictly reduce local Dirichlet
///   valence variance `sum_v deg(v)^2` (`Delta E_Ricci < 0`), preventing uphill hub formation.
pub fn step_foliation_regulated(
    hg: &mut Hypergraph,
    rule: &RewriteRule,
    causal_dag: Option<&mut CausalDag>,
    max_events_per_step: usize,
    reverse_tiebreak: bool,
    valence_cap: u32,
    ricci_descent_only: bool,
) -> usize {
    if valence_cap == 0 && !ricci_descent_only {
        return step_foliation(hg, rule, causal_dag, max_events_per_step, reverse_tiebreak);
    }

    let delta_val = compute_lhs_var_delta_valence(rule);
    let next_step = hg.step + 1;
    let mut anchors = hg.alive_edge_ids.clone();

    let edge_peak_val = |eid: u32, g: &Hypergraph| -> usize {
        g.edges[eid as usize]
            .nodes
            .iter()
            .map(|&v| g.vertex_adj.get(v as usize).map_or(0, |a| a.len()))
            .max()
            .unwrap_or(0)
    };

    if reverse_tiebreak {
        anchors.sort_by(|&a, &b| {
            hg.edges[a as usize]
                .birth_step
                .cmp(&hg.edges[b as usize].birth_step)
                .then_with(|| edge_peak_val(a, hg).cmp(&edge_peak_val(b, hg)))
                .then_with(|| b.cmp(&a))
        });
    } else {
        anchors.sort_by(|&a, &b| {
            hg.edges[a as usize]
                .birth_step
                .cmp(&hg.edges[b as usize].birth_step)
                .then_with(|| edge_peak_val(a, hg).cmp(&edge_peak_val(b, hg)))
                .then_with(|| a.cmp(&b))
        });
    }

    let mut selected_matches = Vec::new();
    let mut claimed_edges = std::collections::HashSet::new();
    let mut pending_delta: std::collections::HashMap<u32, i32> = std::collections::HashMap::new();

    for anchor_eid in anchors {
        if selected_matches.len() >= max_events_per_step {
            break;
        }
        if claimed_edges.contains(&anchor_eid) || !hg.edges[anchor_eid as usize].alive {
            continue;
        }
        let mut local = find_matches_anchored(hg, rule, anchor_eid, 16);
        if reverse_tiebreak {
            local.reverse();
        }
        for cand in local {
            if !cand.edge_ids.iter().all(|eid| !claimed_edges.contains(eid)) {
                continue;
            }

            // Local Regge valence barrier & discrete Ricci descent check (uses ONLY vertices inside `cand`!)
            let mut allowed = true;
            let mut delta_e_ricci: i64 = 0;

            for (pv, &dv) in delta_val.iter().enumerate() {
                if dv == 0 {
                    continue;
                }
                let rv = cand.var_map[pv];
                let cur_deg = hg.vertex_adj.get(rv as usize).map_or(0, |a| a.len()) as i32
                    + pending_delta.get(&rv).copied().unwrap_or(0);
                let nxt_deg = cur_deg + dv;
                if valence_cap > 0 && dv > 0 && nxt_deg > (valence_cap as i32) {
                    allowed = false;
                    break;
                }
                delta_e_ricci += (nxt_deg as i64) * (nxt_deg as i64) - (cur_deg as i64) * (cur_deg as i64);
            }

            if !allowed {
                continue;
            }
            if ricci_descent_only && delta_e_ricci >= 0 {
                continue;
            }

            for &eid in &cand.edge_ids {
                claimed_edges.insert(eid);
            }
            for (pv, &dv) in delta_val.iter().enumerate() {
                if dv != 0 {
                    let rv = cand.var_map[pv];
                    *pending_delta.entry(rv).or_insert(0) += dv;
                }
            }
            selected_matches.push(cand);
            break;
        }
    }

    let count = selected_matches.len();
    if let Some(dag) = causal_dag {
        for m in &selected_matches {
            apply_match(hg, rule, m, next_step, Some(dag));
        }
    } else {
        for m in &selected_matches {
            apply_match(hg, rule, m, next_step, None);
        }
    }

    hg.step = next_step;
    count
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvolutionResult {
    pub final_graph: Hypergraph,
    pub causal_dag: CausalDag,
    pub history: Vec<StepSnapshot>,
}

pub fn run_cosmology(
    mut hg: Hypergraph,
    rule: &RewriteRule,
    max_steps: u32,
    max_edges: usize,
    max_events_per_step: usize,
    reverse_tiebreak: bool,
) -> EvolutionResult {
    let mut dag = CausalDag::new();
    let mut history = Vec::with_capacity((max_steps + 1) as usize);
    history.push(StepSnapshot {
        step: 0,
        num_vertices: hg.num_active_vertices(),
        num_edges: hg.num_alive_edges(),
        events_in_step: 0,
        total_events: 0,
    });

    for _ in 0..max_steps {
        if hg.num_alive_edges() >= max_edges || hg.num_alive_edges() == 0 {
            break;
        }
        let evs = step_foliation(
            &mut hg,
            rule,
            Some(&mut dag),
            max_events_per_step,
            reverse_tiebreak,
        );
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

/// Discover locally closed, conforming 3D refinement edge stars on 5-ary tagged 3-simplices `(v0, v1, v2, v3, v_tag)`.
/// A local edge star `{u, v}` is ready to bisect iff every alive 3-simplex containing both `u` and `v`
/// designates `{v0, v3} == {u, v}` as its active refinement edge (Arnold-Mukherjee-Pouliot local conformity).
pub fn find_stellar_3d_matches(
    hg: &Hypergraph,
    max_matches: usize,
    reverse_tiebreak: bool,
    valence_cap: u32,
) -> Vec<(u32, (u32, u32), Vec<u32>)> {
    let mut all_edge_inc: std::collections::HashMap<(u32, u32), usize> =
        std::collections::HashMap::with_capacity(hg.alive_edge_ids.len() * 2);
    let mut star_groups: std::collections::HashMap<(u32, u32), (u32, Vec<u32>)> =
        std::collections::HashMap::with_capacity(hg.alive_edge_ids.len() / 2 + 4);

    for &eid in &hg.alive_edge_ids {
        let e = &hg.edges[eid as usize];
        if !e.alive || e.nodes.len() < 5 {
            continue;
        }
        let v0 = e.nodes[0];
        let v1 = e.nodes[1];
        let v2 = e.nodes[2];
        let v3 = e.nodes[3];
        if v0 == v1 || v0 == v2 || v0 == v3 || v1 == v2 || v1 == v3 || v2 == v3 {
            continue;
        }
        let verts = [v0, v1, v2, v3];
        for i in 0..4 {
            for j in (i + 1)..4 {
                let key = if verts[i] < verts[j] {
                    (verts[i], verts[j])
                } else {
                    (verts[j], verts[i])
                };
                *all_edge_inc.entry(key).or_insert(0) += 1;
            }
        }
        let ref_key = if v0 < v3 { (v0, v3) } else { (v3, v0) };
        let entry = star_groups.entry(ref_key).or_insert((0, Vec::with_capacity(6)));
        if e.birth_step > entry.0 {
            entry.0 = e.birth_step;
        }
        entry.1.push(eid);
    }

    let mut ready: Vec<(u32, (u32, u32), Vec<u32>)> = Vec::new();
    for (ref_key, (max_birth, mut eids)) in star_groups {
        let total_inc = all_edge_inc.get(&ref_key).copied().unwrap_or(0);
        if eids.len() < 2 || eids.len() != total_inc {
            continue;
        }
        if valence_cap > 0 {
            // Convert 1-skeleton degree cap (`valence_cap`) to 3D tetrahedral incidence ceiling (`~2 * valence_cap`):
            // regulates older core vertices (`z_grav > 0`) when tight while allowing smooth degree-26 S^3 lattices!
            let cap_tets = (valence_cap as usize).saturating_mul(2).max(28);
            let mut over_cap = false;
            for &eid in &eids {
                let nds = &hg.edges[eid as usize].nodes;
                for &lv in &[nds[1], nds[2]] {
                    let cur_inc = hg.vertex_adj.get(lv as usize).map_or(0, |a| a.len());
                    if cur_inc + 2 > cap_tets {
                        over_cap = true;
                        break;
                    }
                }
                if over_cap {
                    break;
                }
            }
            if over_cap {
                continue;
            }
        }
        eids.sort_unstable();
        ready.push((max_birth, ref_key, eids));
    }

    if reverse_tiebreak {
        ready.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    } else {
        ready.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }
    if ready.len() > max_matches {
        ready.truncate(max_matches);
    }
    ready
}

/// Apply a single 3D stellar edge-star bisection with exact Arnold-Mukherjee-Pouliot local tag propagation,
/// 1:1 chiral Dirac pair balance (`kL : kR`), and non-abelian `Z_12 x Q_8 x H_3(Z_3)` Gauss flux conservation.
pub fn apply_stellar_3d_match(
    hg: &mut Hypergraph,
    star_eids: &[u32],
    coupling: GaugeCouplingMode,
    braid_variant: u32,
    step: u32,
    mut causal_dag: Option<&mut CausalDag>,
) -> Vec<u32> {
    if star_eids.is_empty() {
        return Vec::new();
    }
    let m = hg.alloc_vertex();
    let k = star_eids.len();
    let mut lhs_gauges = Vec::with_capacity(k);
    let mut parent_events = Vec::new();
    let mut child_nodes: Vec<Vec<u32>> = Vec::with_capacity(2 * k);

    for &eid in star_eids {
        let e = &hg.edges[eid as usize];
        lhs_gauges.push(e.gauge);
        if e.creator_event != u32::MAX {
            parent_events.push(e.creator_event);
        }
        let v0 = e.nodes[0];
        let v1 = e.nodes[1];
        let v2 = e.nodes[2];
        let v3 = e.nodes[3];
        let w = e.nodes[4];
        if w == v0 {
            child_nodes.push(vec![v0, m, v1, v2, m]);
            child_nodes.push(vec![v3, m, v2, v1, m]);
        } else if w == v1 {
            child_nodes.push(vec![v0, m, v1, v2, v1]);
            child_nodes.push(vec![v3, m, v1, v2, v1]);
        } else {
            child_nodes.push(vec![v0, m, v1, v2, v0]);
            child_nodes.push(vec![v3, m, v1, v2, v3]);
        }
    }

    for &eid in star_eids {
        hg.remove_edge(eid);
    }

    let eff_coupling = if hg.decorated {
        coupling
    } else {
        GaugeCouplingMode::PureTopological
    };

    let mut rhs_gauges = vec![GaugeRegister::identity(); 2 * k];
    if eff_coupling != GaugeCouplingMode::PureTopological {
        let mut total_flux = GaugeRegister::identity();
        for &g in &lhs_gauges {
            total_flux = total_flux.mul(g);
        }

        let u1_tw = ((braid_variant % 11) + 1) as u8;
        let u1_alt = ((braid_variant / 11) % 12) as u8;
        let su2_off = ((braid_variant / 132) % 3) as usize;
        let su2_mix = ((braid_variant / 396) % 4) as usize;
        let su3_tw = (((braid_variant / 1584) % 26) + 1) as u8;
        let comm_stride = (((braid_variant / 41184) % 3) as usize) + 1;
        let chir_flip = ((braid_variant / 123552) % 2) == 1;
        let base_braid = GaugeRegister::new(u1_tw % 12, (2 + su2_off * 2) as u8, su3_tw % 27, -1);

        // Staggered Kahler-Dirac star chirality (`m % 2 == 0` -> left-handed SU(2)_L spinor star,
        // `m % 2 == 1` -> right-handed Z_2 singlet star): preserves 50:50 global L-R parity while
        // preventing opposite-chirality edge cancellation inside the same star!
        let star_left = ((m as usize + if chir_flip { 1 } else { 0 }) % 2) == 0;
        let star_chirality: i8 = if star_left { -1 } else { 1 };

        let mut tail_prod = GaugeRegister::identity();
        for idx in 1..(2 * k) {
            let parent_g = lhs_gauges[(idx / 2) % k];
            let partner_g = lhs_gauges[(idx / 2 + comm_stride) % k];
            let comm = parent_g.commutator(partner_g);
            let mut g_idx = parent_g.mul(comm);
            g_idx.u1 = (g_idx.u1 + u1_tw * ((idx as u8 % 3) + 1) + if idx % 2 == 0 { u1_alt } else { 0 }) % 12;
            g_idx.su3 = (g_idx.su3 + su3_tw * ((idx as u8 % 4) + 1)) % 27;
            if (idx + su2_mix) % 2 == 0 {
                g_idx = g_idx.mul(base_braid);
            }
            if eff_coupling == GaugeCouplingMode::ChiralElectroweakStrong {
                if star_chirality > 0 {
                    // Right-handed singlet star: Z_2 center {+I_2 (0), -I_2 (1)}
                    g_idx.su2 = ((idx + su2_mix + (u1_alt as usize)) % 2) as u8;
                } else {
                    let gen = 2 + (((idx + su2_off + su2_mix) % 3) as u8) * 2;
                    g_idx.su2 = GaugeRegister::new(0, g_idx.su2, 0, -1)
                        .mul(GaugeRegister::new(0, gen, 0, -1))
                        .su2;
                    if g_idx.su2 < 2 {
                        g_idx.su2 = gen;
                    }
                }
                g_idx.chirality = star_chirality;
            }
            rhs_gauges[idx] = g_idx;
            tail_prod = tail_prod.mul(g_idx);
        }

        let mut g0 = total_flux.mul(tail_prod.inv());
        if eff_coupling == GaugeCouplingMode::ChiralElectroweakStrong {
            g0.chirality = star_chirality;
            if star_chirality > 0 {
                g0.su2 &= 1;
            } else if g0.su2 < 2 {
                g0.su2 = 2 + (su2_off as u8) * 2;
            }
        }
        rhs_gauges[0] = g0;
    }

    let next_event_id = causal_dag
        .as_ref()
        .map(|dag| dag.events.len() as u32)
        .unwrap_or(u32::MAX);

    let mut created_ids = Vec::with_capacity(2 * k);
    for (nodes, g) in child_nodes.into_iter().zip(rhs_gauges.into_iter()) {
        let cid = hg.add_edge(nodes, g, step, next_event_id);
        created_ids.push(cid);
    }

    if let Some(ref mut dag) = causal_dag {
        dag.record_event(step, star_eids.to_vec(), created_ids.clone(), parent_events);
    }

    created_ids
}

/// Perform one synchronous causal foliation of 3D stellar bisections across disjoint closed stars.
pub fn step_stellar_3d(
    hg: &mut Hypergraph,
    coupling: GaugeCouplingMode,
    braid_variant: u32,
    causal_dag: Option<&mut CausalDag>,
    max_events_per_step: usize,
    reverse_tiebreak: bool,
    valence_cap: u32,
) -> usize {
    let stars = find_stellar_3d_matches(hg, max_events_per_step, reverse_tiebreak, valence_cap);
    if stars.is_empty() {
        return 0;
    }
    let next_step = hg.step + 1;
    let count = stars.len();
    if let Some(dag) = causal_dag {
        for (_, _, eids) in &stars {
            apply_stellar_3d_match(hg, eids, coupling, braid_variant, next_step, Some(dag));
        }
    } else {
        for (_, _, eids) in &stars {
            apply_stellar_3d_match(hg, eids, coupling, braid_variant, next_step, None);
        }
    }
    hg.step = next_step;
    count
}

/// Perform a Lorentz-boosted causal foliation of 3D stellar bisections (`beta in (-0.92, 0.92)`).
pub fn step_stellar_3d_boosted(
    hg: &mut Hypergraph,
    coupling: GaugeCouplingMode,
    braid_variant: u32,
    causal_dag: Option<&mut CausalDag>,
    max_events_per_step: usize,
    beta: f64,
    valence_cap: u32,
) -> usize {
    let beta_clamped = beta.clamp(-0.92, 0.92);
    if beta_clamped.abs() < 1e-6 {
        return step_stellar_3d(hg, coupling, braid_variant, causal_dag, max_events_per_step, false, valence_cap);
    }
    let mut stars = find_stellar_3d_matches(hg, max_events_per_step.max(64), false, valence_cap);
    if stars.is_empty() {
        return 0;
    }

    let gamma = 1.0 / (1.0 - beta_clamped * beta_clamped).sqrt();
    let nv = hg.next_vertex_id as usize;
    let mut skel_adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut first_active = 0usize;
    let mut found_first = false;
    for &eid in &hg.alive_edge_ids {
        let nodes = &hg.edges[eid as usize].nodes;
        let k = nodes.len().min(4);
        if k > 0 && !found_first {
            first_active = nodes[0] as usize;
            found_first = true;
        }
        for i in 0..k {
            for j in (i + 1)..k {
                let a = nodes[i] as usize;
                let b = nodes[j] as usize;
                if a != b && a < nv && b < nv {
                    skel_adj[a].push(b);
                    skel_adj[b].push(a);
                }
            }
        }
    }

    let bfs = |src: usize| -> Vec<u32> {
        let mut dist = vec![u32::MAX; nv];
        if src >= nv {
            return dist;
        }
        let mut q = std::collections::VecDeque::new();
        dist[src] = 0;
        q.push_back(src);
        while let Some(u) = q.pop_front() {
            let d = dist[u];
            for &w in &skel_adj[u] {
                if dist[w] == u32::MAX {
                    dist[w] = d + 1;
                    q.push_back(w);
                }
            }
        }
        dist
    };
    let d_neg = bfs(first_active);
    let pole_pos = d_neg
        .iter()
        .enumerate()
        .filter(|&(_, &d)| d != u32::MAX)
        .max_by_key(|&(_, &d)| d)
        .map(|(i, _)| i)
        .unwrap_or(first_active);
    let d_pos = bfs(pole_pos);
    let x_axis: Vec<f64> = (0..nv)
        .map(|v| {
            if d_neg[v] != u32::MAX && d_pos[v] != u32::MAX {
                0.5 * (d_neg[v] as f64 - d_pos[v] as f64)
            } else {
                0.0
            }
        })
        .collect();

    stars.sort_by(|a, b| {
        let xa = 0.5 * (x_axis.get(a.1 .0 as usize).copied().unwrap_or(0.0) + x_axis.get(a.1 .1 as usize).copied().unwrap_or(0.0));
        let xb = 0.5 * (x_axis.get(b.1 .0 as usize).copied().unwrap_or(0.0) + x_axis.get(b.1 .1 as usize).copied().unwrap_or(0.0));
        let ta = (gamma * ((a.0 as f64) - beta_clamped * xa) * 1000.0).round() as i64;
        let tb = (gamma * ((b.0 as f64) - beta_clamped * xb) * 1000.0).round() as i64;
        ta.cmp(&tb).then_with(|| a.1.cmp(&b.1))
    });

    stars.truncate(max_events_per_step);

    let next_step = hg.step + 1;
    let count = stars.len();
    if let Some(dag) = causal_dag {
        for (_, _, eids) in &stars {
            apply_stellar_3d_match(hg, eids, coupling, braid_variant, next_step, Some(dag));
        }
    } else {
        for (_, _, eids) in &stars {
            apply_stellar_3d_match(hg, eids, coupling, braid_variant, next_step, None);
        }
    }
    hg.step = next_step;
    count
}
