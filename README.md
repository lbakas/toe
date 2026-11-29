# TOE — Hypergraph Cosmology, Gravity & Standard Model Engine

High-performance hybrid **Rust (`PyO3` + `rayon`) + Apple Metal GPU (`mlx`) + Python** framework for simulating and screening hypergraph rewrite rules under **Big Bang initial conditions**, **emergent General Relativity**, and **Standard Model ($U(1)_Y \times SU(2)_L \times SU(3)_C$) chiral gauge symmetries**.

---

## Architecture

1. **Compile-Down Hybrid Hypergraph Core ([src/model.rs](file:///Users/lbakas/Projects/toe/src/model.rs), [src/compiler.rs](file:///Users/lbakas/Projects/toe/src/compiler.rs))**
   - Arena-allocated ordered hypergraphs (`u32` indices, $O(1)$ active swap-remove, incremental vertex incidence lists).
   - Supports **Pure Unlabeled Topological Rules** (`coupling="pure"`, strict Wolfram/Gorard program) and **Gauge-Decorated Rules** (`coupling="ym"` or `"chiral_sm"`) carrying compact exact discrete subgroups:
     - $\mathbb{Z}_{12} \subset U(1)_Y$ hypercharge phases,
     - Quaternion group $Q_8 \subset SU(2)_L$ ($2 \times 2$ non-abelian Pauli-quaternion unitaries),
     - Weyl-Heisenberg group $H_3(\mathbb{Z}_3) \subset SU(3)_C$ ($3 \times 3$ non-abelian clock-and-shift unitaries with $\det U = 1$),
     - Oriented simplex chirality $\chi \in \{-1, 0, +1\}$.
   - **Compile-Down Gadget Compiler**: Compiles decorated hypergraphs into **100% pure unlabeled hypergraphs** using vertex-relabeling-invariant sub-hypergraph motifs and verifies lossless topological recovery.

2. **Incremental Rewriting, Causal DAG & Multiway Canonicalization ([src/engine.rs](file:///Users/lbakas/Projects/toe/src/engine.rs), [src/multiway.rs](file:///Users/lbakas/Projects/toe/src/multiway.rs))**
   - Local `vertex_adj`-anchored pattern matching (`O(deg^{m-1})`) with generational cosmological foliations.
   - Zero-overhead on-the-fly **Causal Event DAG** tracking.
   - 128-bit `blake3` **Weisfeiler-Lehman bipartite Levi canonical hashing** for multiway state deduplication, diamond confluence (discrete general covariance), and local automorphism orbit spectroscopy.

3. **Physics Diagnostic Suite ([src/geometry.rs](file:///Users/lbakas/Projects/toe/src/geometry.rs), [gpu_diagnostics.py](file:///Users/lbakas/Projects/toe/python/toe/gpu_diagnostics.py))**
   - **Big Bang & Dimensionality**: Early inflationary growth rate, late power-law exponent, causal past light-cone **horizon overlap**, geodesic **Hausdorff dimension** $d_H(r)$, and Metal GPU **spectral dimension flow** $d_S(\tau)$.
   - **Emergent Gravity**: Fast Rust **Augmented Forman-Ricci curvature**, batched Metal GPU **Sinkhorn-Knopp Ollivier-Ricci curvature** $\kappa(u,v) = 1 - W_1(\mu_u, \mu_v)/d(u,v)$, and the **4D Benincasa-Dowker causal action** $S_{\text{BD}} = N - N_0 + 9N_1 - 16N_2 + 8N_3$.
   - **Standard Model & Chirality**: Batched Metal GPU unitary **Wilson loops** $W_G(C) = \frac{1}{N_c}\operatorname{Re}\operatorname{Tr}\prod_{e \in C} U_e$ across loop perimeters, Yang-Mills plaquette action, left-vs-right $SU(2)_L$ chiral coupling asymmetry, and oriented causal-cone parity violation.

4. **4-Stage Funnel Rule Search ([src/funnel.rs](file:///Users/lbakas/Projects/toe/src/funnel.rs), [pipeline.py](file:///Users/lbakas/Projects/toe/python/toe/pipeline.py))**
   - **Stage 0 (`< 1 ms`, Rust `rayon`)**: Rejects halting, disconnected dust, 1D filament, and hyperbolic expander rules.
   - **Stage 1 (`~10–30 ms`, Rust `rayon`)**: Screens multiway diamond confluence and foliation tie-break covariance.
   - **Stage 2 (`~0.1–1 s`)**: Screens medium-scale spatial dimensionality ($d_H \in [1.5, 5.5]$).
   - **Stage 3 (Deep Probe)**: Full Metal GPU Ollivier-Ricci, spectral dimension, 4D Benincasa-Dowker action, $U(1)\times SU(2)\times SU(3)$ Wilson loops, and pure topological compile-down verification.

---

## Quick Start

```bash
# List curated Big Bang / Gravity / Standard Model universe rules
.venv/bin/toe list

# Simulate the Chiral Einstein-Yang-Mills 3D Big Bang universe + export 3D viewer data
.venv/bin/toe simulate --rule big_bang_sm_3d --export-viewer viewer/sim_data.js

# Simulate pure unlabeled Wolfram/Gorard gravity rule
.venv/bin/toe simulate --rule gorard_pure_gravity

# Run the 4-stage parallel rule search funnel across catalog + procedural mutations
.venv/bin/toe sweep --procedural 18 --coupling chiral_sm

# Verify decorated -> pure unlabeled hypergraph compilation & relabeling invariance
.venv/bin/toe compile-down --rule big_bang_sm_3d --steps 4

# Simulate a single 3+1D photon wavepacket (L=24 -> 13,824 vertices, ~40k plaquettes) + omega(k) dispersion
.venv/bin/toe photon-sim --mode string_net_3d --box-l 24 --export-viewer viewer/sim_data.js

# Screen candidate hypergraph vacua for 3+1D single-photon viability (3D vs 2D vs disordered foams)
.venv/bin/toe photon-search --box-l-3d 20 --box-l-2d 36

# Run an adaptive Matter + Quantum + Relativity (MRQ) evolutionary discovery wave
.venv/bin/toe mrq-wave --wave 1 --duration-sec 3600 --output-dir runs/overnight_mrq

# Validate Top-5 MRQ rules across 10k-30k hyperedges and run 4-way falsification ablations
.venv/bin/toe mrq-validate --output-dir runs/overnight_mrq --top-k 5 --scales 10000,20000,30000

# Discover & audit 21-gate Smooth Riemannian 3-Manifold rules (global S^3 + embedded horizon pocket)
.venv/bin/toe smooth-search --variants 100 --top-k-deep 6 --output-dir runs/smooth_space_v6 --export-viewer public/sim_data_smooth.js

# Run the full 24-test physics, negative-control & smooth-3-manifold calibration suite
.venv/bin/pytest -v
```

Open [viewer/index.html](file:///Users/lbakas/Projects/toe/viewer/index.html) in a browser after running `toe simulate` to interactively explore the 3D spatial hypergraph colored by **Ricci curvature**, **$SU(3)_C$ color triality**, **$SU(2)_L$ spin**, **$U(1)_Y$ phase**, or **chirality**.
