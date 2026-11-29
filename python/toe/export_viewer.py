"""Export 3D spectral embeddings, curvature heatmaps, causal cones, and SM gauge fields for the interactive viewer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh


def compute_3d_spectral_embedding(num_vertices: int, projected_links: list) -> np.ndarray:
    """Compute smooth 3D Laplacian spectral coordinates for visualizing emergent spatial manifold geometry."""
    if num_vertices == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if num_vertices <= 4 or not projected_links:
        ang = np.linspace(0, 2 * np.pi, num_vertices, endpoint=False)
        return np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=1).astype(np.float32)

    rows, cols = [], []
    for u, v, _ in projected_links:
        rows.extend([u, v])
        cols.extend([v, u])
    data = np.ones(len(rows), dtype=np.float32)
    adj = csr_matrix((data, (rows, cols)), shape=(num_vertices, num_vertices))
    deg = np.array(adj.sum(axis=1)).ravel()
    inv_sqrt_deg = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
    d_half = csr_matrix((inv_sqrt_deg, (np.arange(num_vertices), np.arange(num_vertices))))
    norm_lap = csr_matrix(np.eye(num_vertices, dtype=np.float32)) - (d_half @ adj @ d_half)

    try:
        k = min(5, num_vertices - 1)
        max_it = 280 if num_vertices > 2500 else 600
        tol_val = 3e-3 if num_vertices > 2500 else 1e-3
        v0_det = np.sin(np.arange(1, num_vertices + 1, dtype=np.float32) * 0.618034)
        evals, vecs = eigsh(norm_lap, k=k, which="SM", v0=v0_det, maxiter=max_it, tol=tol_val)
        order = np.argsort(evals)
        evals = evals[order]
        vecs = vecs[:, order]
        # Detect closed 3-sphere S^3 manifolds in R^4 (4-fold near-degenerate fundamental shell lambda_1..lambda_4)
        # and unfold without hemisphere overlap via conformal stereographic projection S^3 -> B^3 subset R^3!
        if (
            vecs.shape[1] >= 5
            and evals[1] > 1e-5
            and evals[4] <= 1.28 * evals[1]
        ):
            v4 = vecs[:, 1:5].astype(np.float64)
            v4 -= np.mean(v4, axis=0, keepdims=True)
            r4 = np.linalg.norm(v4, axis=1, keepdims=True)
            u4 = v4 / np.maximum(r4, 1e-8)
            # Rotate R^4 basis deterministically so vertex 0 sits at south pole (0,0,0,-1), far from stereographic north pole +1!
            south_target = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)
            diff_h = u4[0] - south_target
            nh = float(np.linalg.norm(diff_h))
            if nh > 1e-8:
                hh = diff_h / nh
                u4 = u4 - 2.0 * np.outer(u4 @ hh, hh)
            denom = 1.52 - u4[:, 3:4]
            coords = (u4[:, 0:3] / denom).astype(np.float32)
        else:
            coords = vecs[:, 1:4] if vecs.shape[1] >= 4 else np.pad(vecs[:, 1:], ((0, 0), (0, 4 - vecs.shape[1])))
    except Exception:
        rng = np.random.default_rng(7)
        coords = rng.normal(size=(num_vertices, 3))

    max_abs = float(np.max(np.abs(coords))) or 1.0
    return (coords / max_abs * 12.0).astype(np.float32)


def export_simulation_for_viewer(diag_bundle: Dict[str, object], output_js_path: Path) -> Path:
    """Write `window.TOE_SIM_DATA = ...` bundle consumed directly by `viewer/index.html`."""
    sim = diag_bundle["simulation"]
    geom = sim["geometry"]
    verts = sim["vertices"]
    links = sim["projected_links"]

    # Subsample visual links if huge so 60 FPS interactive WebGL remains effortless
    coords = compute_3d_spectral_embedding(len(verts), links)
    visual_links = links if len(links) <= 4500 else links[:: max(1, len(links) // 4500)]
    causal_links = sim["causal_links"]
    visual_causal = causal_links[-1200:] if len(causal_links) > 1200 else causal_links

    bundle = {
        "spec": diag_bundle["spec"],
        "toe_fitness_score": diag_bundle["toe_fitness_score"],
        "timing_sec": diag_bundle["timing_sec"],
        "wl_hash_hex": sim["wl_hash_hex"],
        "history": sim["history"],
        "geometry": {
            k: v
            for k, v in geom.items()
            if k != "vertex_forman_scalar"
        },
        "gpu_observables": diag_bundle["gpu_observables"],
        "multiway": diag_bundle["multiway"],
        "compile_down": diag_bundle["compile_down"],
        "nodes": [
            {
                "id": int(verts[i]),
                "x": round(float(coords[i, 0]), 4),
                "y": round(float(coords[i, 1]), 4),
                "z": round(float(coords[i, 2]), 4),
                "ricci": round(float(geom["vertex_forman_scalar"][i]), 4),
            }
            for i in range(len(verts))
        ],
        "links": [
            {
                "u": int(u),
                "v": int(v),
                "u1": int(g[0]),
                "su2": int(g[1]),
                "su3": int(g[2]),
                "chirality": int(g[3]),
            }
            for u, v, g in visual_links
        ],
        "causal_links": [[int(a), int(b)] for a, b in visual_causal],
    }

    output_js_path.parent.mkdir(parents=True, exist_ok=True)
    payload_str = json.dumps(bundle, indent=2)
    output_js_path.write_text(f"window.TOE_SIM_DATA = {payload_str};\n", encoding="utf-8")
    return output_js_path
