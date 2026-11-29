"""Apple Silicon Metal (`mlx`) GPU-accelerated physics diagnostics for hypergraph universes.

Computes the three computationally intensive continuum/gauge observables on unified memory GPU:
1. Spectral Dimension Flow d_S(tau) via heat-kernel / lazy random-walk return probabilities.
2. Batched Ollivier-Ricci Curvature kappa(u, v) = 1 - W_1(mu_u, mu_v) / d(u, v) via log-domain
   Sinkhorn-Knopp optimal transport (with exact SciPy linear-programming cross-validation).
3. Standard Model U(1)_Y x SU(2)_L x SU(3)_C Unitary Link Representations & Batched Wilson Loops
   around spatial cycles of varying perimeter/area, plus left/right chiral sector coupling asymmetry.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:  # pragma: no cover
    mx = None
    HAS_MLX = False


def metal_available() -> bool:
    if not HAS_MLX:
        return False
    try:
        return "gpu" in str(mx.default_device()).lower()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 1. Exact Unitary Matrix Representations for Z_12 x Q_8 x H_3(Z_3)
# ---------------------------------------------------------------------------

def _build_q8_unitaries() -> np.ndarray:
    """Return exact (8, 2, 2) complex64 SU(2) quaternion matrices:
    0:+I, 1:-I, 2:+i*sigma_x, 3:-i*sigma_x, 4:+i*sigma_y, 5:-i*sigma_y, 6:+i*sigma_z, 7:-i*sigma_z
    """
    i2 = np.eye(2, dtype=np.complex64)
    ix = np.array([[0, 1j], [1j, 0]], dtype=np.complex64)
    iy = np.array([[0, 1], [-1, 0]], dtype=np.complex64)
    iz = np.array([[1j, 0], [0, -1j]], dtype=np.complex64)
    return np.stack([i2, -i2, ix, -ix, iy, -iy, iz, -iz], axis=0)


def _build_h3_su3_unitaries() -> np.ndarray:
    """Return exact (27, 3, 3) complex64 non-abelian Weyl-Heisenberg subgroup matrices in U(3)/SU(3):
    U(a, b, c) = omega^c * X^a * Z^b, where omega = exp(2*pi*i/3).
    Note det(X) = 1, det(Z) = 1, and omega^3 = 1 so every U(a,b,c) has det(U) = 1 (exact SU(3) subgroup!).
    """
    omega = np.exp(2j * np.pi / 3.0).astype(np.complex64)
    x_mat = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.complex64)
    z_mat = np.diag(np.array([1.0, omega, omega**2], dtype=np.complex64))

    mats = np.zeros((27, 3, 3), dtype=np.complex64)
    for a in range(3):
        xa = np.linalg.matrix_power(x_mat, a)
        for b in range(3):
            zb = np.linalg.matrix_power(z_mat, b)
            xazb = xa @ zb
            for c in range(3):
                idx = 9 * a + 3 * b + c
                mats[idx] = (omega**c) * xazb
    return mats


Q8_MATS = _build_q8_unitaries()
SU3_MATS = _build_h3_su3_unitaries()
U1_PHASES = np.exp(2j * np.pi * np.arange(12) / 12.0).astype(np.complex64)


# ---------------------------------------------------------------------------
# 2. Spectral Dimension Flow d_S(tau) on Apple Metal GPU
# ---------------------------------------------------------------------------

def compute_spectral_dimension_gpu(
    num_vertices: int,
    projected_links: Sequence[Tuple[int, int, Sequence[int]]],
    max_tau: int = 24,
    num_probes: int = 64,
) -> Dict[str, object]:
    if num_vertices < 3 or not projected_links:
        return {
            "spectral_dimension_plateau": 0.0,
            "spectral_dimension_uv": 0.0,
            "spectral_dimension_ir": 0.0,
            "uv_dimensional_reduction": 0.0,
            "return_probabilities": [],
            "d_s_curve": [],
        }

    u_idx = np.array([e[0] for e in projected_links], dtype=np.int32)
    v_idx = np.array([e[1] for e in projected_links], dtype=np.int32)

    deg = np.zeros(num_vertices, dtype=np.float32)
    np.add.at(deg, u_idx, 1.0)
    np.add.at(deg, v_idx, 1.0)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)

    # Exact dense trace on Metal GPU for moderate graphs (V <= 1800), stochastic Hutchinson probes on GPU for large V
    if HAS_MLX and num_vertices <= 1800:
        adj_np = np.zeros((num_vertices, num_vertices), dtype=np.float32)
        adj_np[u_idx, v_idx] = 1.0
        adj_np[v_idx, u_idx] = 1.0
        # Lazy walk P = 0.5 * I + 0.5 * D^-1 A eliminates bipartite parity oscillations!
        p_np = 0.5 * np.eye(num_vertices, dtype=np.float32) + 0.5 * (inv_deg[:, None] * adj_np)
        p_gpu = mx.array(p_np)
        cur = mx.eye(num_vertices, dtype=mx.float32)
        ret_probs = [1.0]
        for _ in range(1, max_tau + 1):
            cur = mx.matmul(cur, p_gpu)
            tr_val = float(mx.sum(mx.diag(cur)).item()) / float(num_vertices)
            ret_probs.append(max(tr_val, 1e-12))
    elif HAS_MLX:
        # Sparse gather-scatter Hutchinson trace estimator on Metal GPU for large V > 1800
        rng = np.random.default_rng(42)
        probes_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(num_vertices, num_probes))
        # Symmetric normalized lazy operator W = 0.5*I + 0.5 * D^{-1/2} A D^{-1/2} has identical spectrum & trace to P!
        inv_sqrt_d = mx.array(np.sqrt(inv_deg))
        u_mx = mx.array(u_idx)
        v_mx = mx.array(v_idx)
        z0 = mx.array(probes_np)
        zt = z0
        ret_probs = [1.0]
        for _ in range(1, max_tau + 1):
            scaled = zt * inv_sqrt_d[:, None]
            agg = mx.zeros_like(zt)
            agg = agg.at[u_mx].add(scaled[v_mx])
            agg = agg.at[v_mx].add(scaled[u_mx])
            zt = 0.5 * zt + 0.5 * (agg * inv_sqrt_d[:, None])
            est = float(mx.mean(mx.sum(z0 * zt, axis=0)).item()) / float(num_vertices)
            ret_probs.append(max(est, 1e-12))
    else:  # pragma: no cover
        adj_np = np.zeros((num_vertices, num_vertices), dtype=np.float32)
        adj_np[u_idx, v_idx] = 1.0
        adj_np[v_idx, u_idx] = 1.0
        p_np = 0.5 * np.eye(num_vertices, dtype=np.float32) + 0.5 * (inv_deg[:, None] * adj_np)
        cur = np.eye(num_vertices, dtype=np.float32)
        ret_probs = [1.0]
        for _ in range(1, max_tau + 1):
            cur = cur @ p_np
            ret_probs.append(max(float(np.trace(cur)) / float(num_vertices), 1e-12))

    # Extract local logarithmic derivative d_S(tau) = -2 * d log P(tau) / d log tau
    # Stop before stationary equilibrium floor 1/V
    eq_floor = 2.2 / float(num_vertices)
    d_s_curve: List[float] = []
    valid_slopes: List[Tuple[int, float]] = []
    for tau in range(1, max_tau):
        p1, p2 = ret_probs[tau], ret_probs[tau + 1]
        slope = -2.0 * (np.log(p2) - np.log(p1)) / (np.log(tau + 1) - np.log(tau))
        d_s_curve.append(float(max(slope, 0.0)))
        if p2 > eq_floor and p1 > p2 * 1.002:
            valid_slopes.append((tau, float(max(slope, 0.0))))

    if not valid_slopes and d_s_curve:
        valid_slopes = [(1, d_s_curve[0])]

    uv_vals = [s for t, s in valid_slopes if t <= 3] or [valid_slopes[0][1]]
    ir_vals = [s for t, s in valid_slopes if t >= 4] or [valid_slopes[-1][1]]
    all_vals = [s for _, s in valid_slopes]

    d_uv = float(np.mean(uv_vals))
    d_ir = float(np.mean(ir_vals))
    d_plat = float(np.median(all_vals))

    return {
        "spectral_dimension_plateau": d_plat,
        "spectral_dimension_uv": d_uv,
        "spectral_dimension_ir": d_ir,
        "uv_dimensional_reduction": float(d_ir - d_uv),
        "return_probabilities": [float(x) for x in ret_probs],
        "d_s_curve": d_s_curve,
    }


# ---------------------------------------------------------------------------
# 3. Batched Ollivier-Ricci Curvature via Log-Domain Sinkhorn on Metal GPU
# ---------------------------------------------------------------------------

def exact_ollivier_ricci_edge_lp(
    u: int,
    v: int,
    adj_sets: Sequence[set],
    laziness: float = 0.2,
) -> float:
    """Exact Wasserstein-1 Ollivier-Ricci curvature via SciPy HiGHS linear programming (reference check)."""
    supp_u = [u] + sorted(adj_sets[u])
    supp_v = [v] + sorted(adj_sets[v])

    mu_u = np.full(len(supp_u), (1.0 - laziness) / max(len(adj_sets[u]), 1), dtype=np.float64)
    mu_u[0] = laziness
    if len(adj_sets[u]) == 0:
        mu_u[0] = 1.0

    mu_v = np.full(len(supp_v), (1.0 - laziness) / max(len(adj_sets[v]), 1), dtype=np.float64)
    mu_v[0] = laziness
    if len(adj_sets[v]) == 0:
        mu_v[0] = 1.0

    ku, kv = len(supp_u), len(supp_v)
    cost = np.zeros((ku, kv), dtype=np.float64)
    for i, x in enumerate(supp_u):
        nx = adj_sets[x]
        for j, y in enumerate(supp_v):
            if x == y:
                cost[i, j] = 0.0
            elif y in nx:
                cost[i, j] = 1.0
            elif nx & adj_sets[y]:
                cost[i, j] = 2.0
            else:
                cost[i, j] = 3.0

    # Solve min <C, Pi> s.t. row sums = mu_u, col sums = mu_v, Pi >= 0
    num_vars = ku * kv
    a_eq = np.zeros((ku + kv, num_vars), dtype=np.float64)
    for i in range(ku):
        a_eq[i, i * kv : (i + 1) * kv] = 1.0
    for j in range(kv):
        a_eq[ku + j, j::kv] = 1.0
    b_eq = np.concatenate([mu_u, mu_v])

    res = linprog(cost.ravel(), A_eq=a_eq[:-1], b_eq=b_eq[:-1], bounds=(0.0, 1.0), method="highs")
    w1 = float(res.fun) if res.success else float(np.sum(cost * np.outer(mu_u, mu_v)))
    return 1.0 - w1


def compute_ollivier_ricci_gpu(
    num_vertices: int,
    projected_links: Sequence[Tuple[int, int, Sequence[int]]],
    max_sampled_edges: int = 256,
    laziness: float = 0.2,
    sinkhorn_reg: float = 0.045,
    sinkhorn_iters: int = 45,
) -> Dict[str, object]:
    if num_vertices < 2 or not projected_links:
        return {
            "mean_ollivier_ricci": 0.0,
            "std_ollivier_ricci": 0.0,
            "positive_ollivier_fraction": 0.0,
            "einstein_defect_coupling_corr": 0.0,
            "sampled_edges": 0,
        }

    adj_sets: List[set] = [set() for _ in range(num_vertices)]
    vertex_flux_energy = np.zeros(num_vertices, dtype=np.float32)

    for u, v, g in projected_links:
        adj_sets[u].add(v)
        adj_sets[v].add(u)
        # Local gauge excitation intensity (non-trivial U(1)/SU(2)/SU(3) link state acts as local T_00 matter-gauge source)
        e_density = float(g[0] != 0) + 1.5 * float(g[1] not in (0, 1)) + 2.0 * float(g[2] != 0)
        vertex_flux_energy[u] += e_density
        vertex_flux_energy[v] += e_density

    total_e = len(projected_links)
    if total_e <= max_sampled_edges:
        chosen = list(projected_links)
    else:
        idxs = np.linspace(0, total_e - 1, max_sampled_edges, dtype=int)
        chosen = [projected_links[i] for i in idxs]

    batch_size = len(chosen)
    max_ku = max(1 + len(adj_sets[u]) for u, _, _ in chosen)
    max_kv = max(1 + len(adj_sets[v]) for _, v, _ in chosen)

    # Assemble padded batch tensors for local Wasserstein-1 distance matrices C in {0, 1, 2, 3}
    mu_batch = np.full((batch_size, max_ku), 1e-12, dtype=np.float32)
    nu_batch = np.full((batch_size, max_kv), 1e-12, dtype=np.float32)
    cost_batch = np.full((batch_size, max_ku, max_kv), 3.0, dtype=np.float32)

    for b, (u, v, _) in enumerate(chosen):
        supp_u = [u] + sorted(adj_sets[u])
        supp_v = [v] + sorted(adj_sets[v])
        ku, kv = len(supp_u), len(supp_v)

        mu_batch[b, 0] = laziness if ku > 1 else 1.0
        if ku > 1:
            mu_batch[b, 1:ku] = (1.0 - laziness) / float(ku - 1)
        mu_batch[b, :ku] /= np.sum(mu_batch[b, :ku])

        nu_batch[b, 0] = laziness if kv > 1 else 1.0
        if kv > 1:
            nu_batch[b, 1:kv] = (1.0 - laziness) / float(kv - 1)
        nu_batch[b, :kv] /= np.sum(nu_batch[b, :kv])

        for i, x in enumerate(supp_u):
            nx = adj_sets[x]
            for j, y in enumerate(supp_v):
                if x == y:
                    cost_batch[b, i, j] = 0.0
                elif y in nx:
                    cost_batch[b, i, j] = 1.0
                elif nx & adj_sets[y]:
                    cost_batch[b, i, j] = 2.0
                else:
                    cost_batch[b, i, j] = 3.0

    # Run batched epsilon-annealed log-domain Sinkhorn-Knopp optimal transport on Apple Metal GPU!
    # Annealing from moderate to small entropic regularization avoids float32 stall on sharp {0,1,2,3} metric walls.
    if HAS_MLX:
        log_mu = mx.log(mx.array(mu_batch))
        log_nu = mx.log(mx.array(nu_batch))
        c_mx = mx.array(cost_batch)

        f = mx.zeros_like(log_mu)
        g = mx.zeros_like(log_nu)
        reg_schedule = [0.35, 0.14, float(sinkhorn_reg)]
        steps_per_stage = max(25, sinkhorn_iters)

        for reg_val in reg_schedule:
            log_k = -c_mx / reg_val
            for _ in range(steps_per_stage):
                # Over-relaxed Bregman update accelerates convergence across 0-cost shared neighborhood overlaps
                f_new = log_mu - mx.logsumexp(log_k + g[:, None, :], axis=2)
                f = 1.35 * f_new - 0.35 * f
                g_new = log_nu - mx.logsumexp(log_k + f[:, :, None], axis=1)
                g = 1.35 * g_new - 0.35 * g
        # Final exact marginal projection step (unrelaxed) so both row & col marginals match tightly
        log_k_final = -c_mx / float(sinkhorn_reg)
        for _ in range(10):
            f = log_mu - mx.logsumexp(log_k_final + g[:, None, :], axis=2)
            g = log_nu - mx.logsumexp(log_k_final + f[:, :, None], axis=1)

        pi = mx.exp(f[:, :, None] + log_k_final + g[:, None, :])
        w1_vals = np.array(mx.sum(pi * c_mx, axis=(1, 2)), dtype=np.float32)
    else:  # pragma: no cover
        w1_vals = np.array(
            [exact_ollivier_ricci_edge_lp(u, v, adj_sets, laziness) for u, v, _ in chosen],
            dtype=np.float32,
        )
        w1_vals = 1.0 - w1_vals

    kappas = 1.0 - w1_vals

    # Accumulate sampled vertex Ricci curvature vs local degree/stress-energy density (discrete Einstein coupling test)
    v_ricci_sum = np.zeros(num_vertices, dtype=np.float32)
    v_ricci_cnt = np.zeros(num_vertices, dtype=np.float32)
    for idx, (u, v, _) in enumerate(chosen):
        k = float(kappas[idx])
        v_ricci_sum[u] += k
        v_ricci_cnt[u] += 1.0
        v_ricci_sum[v] += k
        v_ricci_cnt[v] += 1.0

    mask = v_ricci_cnt > 0
    if int(np.sum(mask)) >= 4:
        local_r = v_ricci_sum[mask] / v_ricci_cnt[mask]
        # Effective stress-energy density proxy: degree excess + gauge field energy
        deg_arr = np.array([len(s) for s in adj_sets], dtype=np.float32)
        t00 = np.abs(deg_arr[mask] - np.mean(deg_arr[mask])) + 0.25 * vertex_flux_energy[mask]
        if np.std(local_r) > 1e-6 and np.std(t00) > 1e-6:
            corr = float(np.corrcoef(np.abs(local_r), t00)[0, 1])
        else:
            corr = 0.0
    else:
        corr = 0.0

    return {
        "mean_ollivier_ricci": float(np.mean(kappas)),
        "std_ollivier_ricci": float(np.std(kappas)),
        "positive_ollivier_fraction": float(np.mean(kappas > 0.0)),
        "einstein_defect_coupling_corr": corr,
        "sampled_edges": batch_size,
    }


# ---------------------------------------------------------------------------
# 4. Standard Model Wilson Loops & Chiral Sector Coupling on Metal GPU
# ---------------------------------------------------------------------------

def _extract_fundamental_cycles(
    num_vertices: int,
    projected_links: Sequence[Tuple[int, int, Sequence[int]]],
    max_cycles: int = 240,
) -> Dict[int, List[List[int]]]:
    """Extract short closed spatial loops grouped by perimeter L in {3, 4, 5, 6} via local BFS trees."""
    adj: List[List[int]] = [[] for _ in range(num_vertices)]
    for u, v, _ in projected_links:
        adj[u].append(v)
        adj[v].append(u)

    cycles_by_len: Dict[int, List[List[int]]] = {3: [], 4: [], 5: [], 6: []}
    seen_canonical = set()

    # Deterministic stride over vertices to sample cycles across the entire spatial manifold
    step = max(1, num_vertices // 60)
    for root in range(0, num_vertices, step):
        parent = {root: -1}
        depth = {root: 0}
        q = deque([root])

        while q:
            u = q.popleft()
            du = depth[u]
            if du >= 3:
                continue
            for v in adj[u]:
                if v not in parent:
                    parent[v] = u
                    depth[v] = du + 1
                    q.append(v)
                elif parent[u] != v:
                    # Found fundamental cycle closing edge (u, v); reconstruct path to LCA
                    path_u = []
                    cur = u
                    while cur != -1:
                        path_u.append(cur)
                        cur = parent[cur]
                    path_v = []
                    cur = v
                    while cur != -1:
                        path_v.append(cur)
                        cur = parent[cur]
                    set_u = set(path_u)
                    lca = next((x for x in path_v if x in set_u), None)
                    if lca is None:
                        continue
                    pu = path_u[: path_u.index(lca) + 1]
                    pv = path_v[: path_v.index(lca)]
                    cyc = pu + pv[::-1]
                    clen = len(cyc)
                    if clen in cycles_by_len and len(cycles_by_len[clen]) < max_cycles:
                        canon = tuple(sorted(cyc))
                        if canon not in seen_canonical:
                            seen_canonical.add(canon)
                            cycles_by_len[clen].append(cyc)

    return cycles_by_len


def _complex_matmul_mlx(a_re, a_im, b_re, b_im):
    """Batched complex matrix multiplication (A_re + i A_im)(B_re + i B_im) on Apple Metal GPU."""
    c_re = mx.matmul(a_re, b_re) - mx.matmul(a_im, b_im)
    c_im = mx.matmul(a_re, b_im) + mx.matmul(a_im, b_re)
    return c_re, c_im


def compute_standard_model_wilson_gpu(
    num_vertices: int,
    projected_links: Sequence[Tuple[int, int, Sequence[int]]],
    decorated: bool,
) -> Dict[str, object]:
    if not projected_links or num_vertices < 3:
        return {
            "wilson_u1_plaquette": 1.0,
            "wilson_su2_plaquette": 1.0,
            "wilson_su3_plaquette": 1.0,
            "yang_mills_action_density": 0.0,
            "su3_area_decay_slope": 0.0,
            "chiral_su2_asymmetry": 0.0,
            "cycles_evaluated": 0,
        }

    # Build oriented link lookup: for u < v store g; for u > v store g^-1
    link_u1: Dict[Tuple[int, int], complex] = {}
    link_su2: Dict[Tuple[int, int], np.ndarray] = {}
    link_su3: Dict[Tuple[int, int], np.ndarray] = {}

    left_su2_non_trivial = []
    right_su2_non_trivial = []

    for u, v, g in projected_links:
        u1_k, su2_q, su3_c, chir = int(g[0]) % 12, int(g[1]) % 8, int(g[2]) % 27, int(g[3])
        p_u1 = U1_PHASES[u1_k]
        m_su2 = Q8_MATS[su2_q]
        m_su3 = SU3_MATS[su3_c]

        link_u1[(u, v)] = p_u1
        link_u1[(v, u)] = np.conj(p_u1)
        link_su2[(u, v)] = m_su2
        link_su2[(v, u)] = m_su2.conj().T
        link_su3[(u, v)] = m_su3
        link_su3[(v, u)] = m_su3.conj().T

        # Track non-abelian SU(2)_L generator activity (states 2..7 are +/-i*sigma_{x,y,z}; 0,1 are +/-I center)
        active_su2 = 1.0 if su2_q >= 2 else 0.0
        if chir < 0:
            left_su2_non_trivial.append(active_su2)
        elif chir > 0:
            right_su2_non_trivial.append(active_su2)

    cycles_by_len = _extract_fundamental_cycles(num_vertices, projected_links)
    total_cycles = sum(len(v) for v in cycles_by_len.values())

    u1_by_l: Dict[int, float] = {}
    su2_by_l: Dict[int, float] = {}
    su3_by_l: Dict[int, float] = {}

    for clen, cycs in cycles_by_len.items():
        if not cycs:
            continue
        b_sz = len(cycs)

        # Assemble (B, L, N_c, N_c) link tensors along each closed loop
        u1_seq = np.ones((b_sz, clen), dtype=np.complex64)
        su2_seq = np.zeros((b_sz, clen, 2, 2), dtype=np.complex64)
        su3_seq = np.zeros((b_sz, clen, 3, 3), dtype=np.complex64)

        for b, cyc in enumerate(cycs):
            for s in range(clen):
                a_node = cyc[s]
                b_node = cyc[(s + 1) % clen]
                u1_seq[b, s] = link_u1[(a_node, b_node)]
                su2_seq[b, s] = link_su2[(a_node, b_node)]
                su3_seq[b, s] = link_su3[(a_node, b_node)]

        u1_holonomy = np.prod(u1_seq, axis=1)
        u1_by_l[clen] = float(np.mean(np.real(u1_holonomy)))

        if HAS_MLX:
            # Batched non-abelian SU(2) and SU(3) holonomy contraction on Apple Metal GPU
            su2_re = mx.array(np.real(su2_seq[:, 0]))
            su2_im = mx.array(np.imag(su2_seq[:, 0]))
            su3_re = mx.array(np.real(su3_seq[:, 0]))
            su3_im = mx.array(np.imag(su3_seq[:, 0]))

            for s in range(1, clen):
                su2_re, su2_im = _complex_matmul_mlx(
                    su2_re,
                    su2_im,
                    mx.array(np.real(su2_seq[:, s])),
                    mx.array(np.imag(su2_seq[:, s])),
                )
                su3_re, su3_im = _complex_matmul_mlx(
                    su3_re,
                    su3_im,
                    mx.array(np.real(su3_seq[:, s])),
                    mx.array(np.imag(su3_seq[:, s])),
                )

            # Re Tr(U_loop) / N_c
            tr_su2 = (su2_re[:, 0, 0] + su2_re[:, 1, 1]) * 0.5
            tr_su3 = (su3_re[:, 0, 0] + su3_re[:, 1, 1] + su3_re[:, 2, 2]) / 3.0
            su2_by_l[clen] = float(mx.mean(tr_su2).item())
            su3_by_l[clen] = float(mx.mean(tr_su3).item())
        else:  # pragma: no cover
            cur2 = su2_seq[:, 0]
            cur3 = su3_seq[:, 0]
            for s in range(1, clen):
                cur2 = cur2 @ su2_seq[:, s]
                cur3 = cur3 @ su3_seq[:, s]
            su2_by_l[clen] = float(np.mean(np.real(np.trace(cur2, axis1=1, axis2=2)) / 2.0))
            su3_by_l[clen] = float(np.mean(np.real(np.trace(cur3, axis1=1, axis2=2)) / 3.0))

    # Elementary plaquette values (smallest cycle length present, typically L=3 or L=4)
    min_l = min(su3_by_l.keys()) if su3_by_l else 3
    w_u1 = u1_by_l.get(min_l, 1.0)
    w_su2 = su2_by_l.get(min_l, 1.0)
    w_su3 = su3_by_l.get(min_l, 1.0)

    # Wilson Yang-Mills plaquette action density: sum_G (1 - Re Tr U_plaq / N_c)
    ym_action = (1.0 - w_u1) + (1.0 - w_su2) + (1.0 - w_su3) if decorated else 0.0

    # Confinement / disorder decay slope across loop sizes L
    lengths = sorted(su3_by_l.keys())
    if len(lengths) >= 2:
        l_arr = np.array(lengths, dtype=np.float64)
        mag_arr = np.array([abs(su3_by_l[l]) + 1e-4 for l in lengths], dtype=np.float64)
        su3_decay = float(-np.polyfit(l_arr, np.log(mag_arr), 1)[0])
    else:
        su3_decay = 0.0

    left_rate = float(np.mean(left_su2_non_trivial)) if left_su2_non_trivial else 0.0
    right_rate = float(np.mean(right_su2_non_trivial)) if right_su2_non_trivial else 0.0
    chiral_su2_asym = left_rate - right_rate

    return {
        "wilson_u1_plaquette": w_u1,
        "wilson_su2_plaquette": w_su2,
        "wilson_su3_plaquette": w_su3,
        "wilson_su3_by_perimeter": {str(k): v for k, v in su3_by_l.items()},
        "yang_mills_action_density": float(ym_action),
        "su3_area_decay_slope": su3_decay,
        "chiral_su2_asymmetry": float(chiral_su2_asym),
        "cycles_evaluated": total_cycles,
    }


def compute_gpu_physics_observables(sim_payload: Dict[str, object]) -> Dict[str, object]:
    """Run all GPU physics diagnostics (Spectral Dimension, Ollivier-Ricci, SM Wilson Loops) on a simulation payload."""
    num_v = len(sim_payload["vertices"])
    links = sim_payload["projected_links"]
    decorated = bool(sim_payload["decorated"])

    spec = compute_spectral_dimension_gpu(num_v, links)
    ricci = compute_ollivier_ricci_gpu(num_v, links)
    wilson = compute_standard_model_wilson_gpu(num_v, links, decorated)

    return {
        "gpu_backend": "apple_metal_mlx" if metal_available() else "cpu_numpy",
        "spectral": spec,
        "ollivier_ricci": ricci,
        "standard_model": wilson,
    }
