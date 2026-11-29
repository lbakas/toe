# BAKO ToE — Hypergraph Cosmology, Smooth 3D Spacetime & Standard Model Engine

[![Live 3D Explorer](https://img.shields.io/badge/Live_3D_Explorer-toe.bako.co-38bdf8?style=flat-square)](https://toe.bako.co/)
[![Research Paper](https://img.shields.io/badge/Paper-PDF_(6_pages)-a78bfa?style=flat-square)](https://toe.bako.co/downloads/paper/bako-toe-paper.pdf)
[![CI](https://github.com/lbakas/toe/actions/workflows/ci.yml/badge.svg)](https://github.com/lbakas/toe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399?style=flat-square)](LICENSE)

High-performance hybrid **Rust (`PyO3` + `rayon`) + Apple Metal GPU (`mlx`, with automatic NumPy CPU fallback) + Python** framework for simulating, screening, and falsifying discrete hypergraph rewrite rules against **21 simultaneous emergent spacetime, quantum, and Standard Model ($U(1)_Y \times SU(2)_L \times SU(3)_C$) gates**.

- **Interactive 3D WebGL Showcase & Results:** https://toe.bako.co/
- **Research Paper (PDF):** https://toe.bako.co/downloads/paper/bako-toe-paper.pdf
- **Releases & Datasets:** https://github.com/lbakas/toe/releases

---

## Key Topologies & 21-Gate Benchmark Results

Out of procedural and evolutionary searches across 4-ary foam rules and 5-ary stellar 3-simplex rules, three benchmark regimes isolate the interplay between **continuum gauge/flavor phenomenology** and **smooth Riemannian 3-manifold topology** (Gate 21 — closed $S^2$ vertex links with Euler characteristic $\chi(\operatorname{Lk}(v)) = 2$):

| Rule ID | Topological Regime | Gates Passed | Smooth $S^2$ Vertex Links | Infrared Spectral Dim $d_S^{\text{IR}}$ | Scale Tested | Global $\chi^2/\text{dof}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`s3_smooth_178718`** | **Global Smooth $S^3$ 3-Manifold** (5-ary AMP stellar bisection) | **21 / 21** | **100.0%** (`2,784 / 2,784` & `11,008 / 11,008`) | $3.198 \to 3.362$ | `65,536` 3-simplices (`max_deg = 26`) | `1.696` |
| **`pocket_smooth_036286`** | **Smooth $B^3$ Interior $\subset$ Causal Horizon** (5-ary stellar pocket) | **19 / 21** | **92.8%** (`2,499` smooth $S^2$ bulk + `194` $S^2$ horizon) | $3.112$ | `14,720` 3-simplices (`max_deg = 26`) | `1.696` |
| **`g0015_0138_lmu`** | **Chiral Foam Continuum Champion** (4-ary quad-face subdivision) | **20 / 21** | `0.0%` (singular high-valence hubs, fails Gate 21) | $2.989 \pm 0.025$ | `100,000` hyperedges (`44,446` vertices) | **0.502** |

All three topologies can be inspected live in the browser at **https://toe.bako.co/#explorer** or locally via [public/index.html](public/index.html) and [viewer/index.html](viewer/index.html).

---

## Architecture

1. **Compile-Down Hybrid Hypergraph Core ([src/model.rs](src/model.rs), [src/compiler.rs](src/compiler.rs))**
   - Arena-allocated ordered hypergraphs (`u32` indices, $O(1)$ swap-remove, incremental vertex incidence lists) supporting 4-ary foam rules and 5-ary Arnold–Mukherjee–Pouliot (AMP) tagged 3-simplex stellar bisection (`stellar_3d = true`).
   - Supports **Pure Unlabeled Topological Rules** (`coupling="pure"`, strict Wolfram/Gorard program) and **Gauge-Decorated Rules** (`coupling="ym"` or `"chiral_sm"`) carrying exact finite non-abelian subgroups:
     - $\mathbb{Z}_{12} \subset U(1)_Y$ hypercharge phases,
     - Quaternion group $Q_8 \subset SU(2)_L$ ($2 \times 2$ Pauli-quaternion unitaries),
     - Weyl–Heisenberg group $H_3(\mathbb{Z}_3) \subset SU(3)_C$ ($3 \times 3$ clock-and-shift unitaries with $\det U = 1$),
     - Oriented simplex chirality $\chi \in \{-1, 0, +1\}$.
   - **Pure Topological Gadget Compiler**: Compiles decorated hypergraphs into **100% pure unlabeled hypergraphs** using vertex-relabeling-invariant sub-hypergraph motifs and verifies exact lossless round-trip recovery.

2. **Incremental Rewriting, Causal DAG & Multiway Canonicalization ([src/engine.rs](src/engine.rs), [src/multiway.rs](src/multiway.rs))**
   - Local `vertex_adj`-anchored pattern matching with generational cosmological foliations and zero-overhead **Causal Event DAG** tracking.
   - 128-bit `blake3` **Weisfeiler–Lehman bipartite Levi canonical hashing** for multiway state deduplication, diamond confluence (discrete general covariance), and local automorphism orbit spectroscopy.

3. **Spacetime, Smooth Manifold & Standard Model Diagnostics ([src/geometry.rs](src/geometry.rs), [python/toe/gpu_diagnostics.py](python/toe/gpu_diagnostics.py), [python/toe/smooth_manifold_search.py](python/toe/smooth_manifold_search.py))**
   - **Smooth PL/Riemannian 3-Manifold Topology (Gate 21)**: Exact per-vertex link complex construction verifying single connected component, pure 2-manifold edge incidence, and Euler characteristic $V - E + F = 2$ ($S^2$ interior vs. $D^2$ causal boundary).
   - **Emergent Gravity & Cosmology**: Early volume growth, causal past light-cone horizon overlap, geodesic Hausdorff dimension $d_H(r)$, spectral dimension flow $d_S(\tau)$, Augmented Forman–Ricci curvature, batched Sinkhorn–Knopp **Ollivier–Ricci curvature** $\kappa(u,v) = 1 - W_1(\mu_u,\mu_v)/d(u,v)$, and 4D **Benincasa–Dowker causal action** $S_{\text{BD}}$.
   - **Standard Model & Quantum Sector**: Unitary $U(1)_Y \times SU(2)_L \times SU(3)_C$ Wilson loops, $SU(3)_C$ flux-tube confinement, left-handed $SU(2)_L$ parity violation, 3-generation Yukawa/CKM/PMNS textures, two-loop RG running, $\mathbb{Z}_2$ topological dark-matter relic density, and Bekenstein–Hawking horizon entropy.

4. **4-Stage Funnel & 21-Gate Adjudicator ([src/funnel.rs](src/funnel.rs), [python/toe/real_rule_adjudicator.py](python/toe/real_rule_adjudicator.py))**
   - **Stage 0 (`< 1 ms`, Rust `rayon`)**: Rejects halting, disconnected dust, 1D filament, and hyperbolic expander rules.
   - **Stage 1 (`~10–30 ms`, Rust `rayon`)**: Screens multiway diamond confluence and foliation tie-break covariance.
   - **Stage 2 (`~0.1–1 s`)**: Screens medium-scale spatial dimensionality ($d_H \in [1.5, 5.5]$).
   - **Stage 3 (Deep 18–21 Gate Audit)**: Runs full continuum, Standard Model, falsification-ablation, and smooth 3-manifold checks.

---

## Installation

### Prerequisites
- **Python** `3.11` – `3.13`
- **Rust** `1.75+` (`cargo` / `rustc` via [rustup.rs](https://rustup.rs))
- *(Optional)* **Apple Silicon macOS (`arm64`)** automatically installs `mlx` for Metal GPU acceleration; Linux and `x86_64` platforms run transparently using the built-in NumPy/SciPy CPU backend.

### Build from Source

```bash
git clone https://github.com/lbakas/toe.git
cd toe

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip maturin pytest
pip install -e ".[dev]"
maturin develop --release

# Verify all 24 calibration, ablation, and 21-gate physics tests pass
pytest -v
```

---

## Quick Start & CLI Usage

```bash
# List curated Big Bang, Gravity, Standard Model, and Smooth 3D rules
toe list

# Discover & audit 21-gate Smooth Riemannian 3-Manifold rules (global S^3 + horizon pocket)
toe smooth-search --variants 100 --top-k-deep 6 \
  --output-dir runs/smooth_space_v6 \
  --export-viewer public/sim_data_smooth.js

# Run the 18-gate Standard Model / cosmology tournament & 100k-edge continuum audit
toe real-adjudicator --generations 3 --pop-size 16 \
  --ultra-edges 100000 --output-dir runs/real_rule_tournament_v5

# Compute zero-parameter 2026-2035 experimental forward predictions (DUNE, Hyper-K, LHCb, LiteBIRD)
toe forward-predict --edges 100000 \
  --output runs/real_rule_tournament_v5/g0015_forward_predictions.json

# Simulate a 3D Big Bang chiral gauge universe and export 3D WebGL viewer bundle
toe simulate --rule big_bang_sm_3d --export-viewer viewer/sim_data.js

# Verify decorated -> 100% pure unlabeled hypergraph compilation & vertex-relabeling invariance
toe compile-down --rule big_bang_sm_3d --steps 4

# Simulate a 3+1D single-photon wavepacket (L=24 -> 13,824 vertices) + omega(k) dispersion
toe photon-sim --mode string_net_3d --box-l 24 --export-viewer viewer/sim_data.js

# Run the full end-to-end verification, forward prediction, figure generation & PDF build
./paper/reproduce_all.sh
```

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [src/](src/) | Rust (`PyO3` + `rayon`) hypergraph engine, 5-ary AMP stellar 3-manifold rewriter, Weisfeiler–Lehman `blake3` canonicalizer, causal DAG, Forman–Ricci & Benincasa–Dowker geometry, and pure-topological gadget compiler. |
| [python/toe/](python/toe/) | Python physics diagnostics, Apple Metal (`mlx`) / NumPy GPU-CPU kernels, 18-gate & 21-gate adjudicators, evolutionary rule search, forward predictions, and `toe` CLI. |
| [tests/](tests/) | 24-test calibration, negative-control, gauge-ablation, compile-down round-trip, and smooth $S^3$ 3-manifold verification suite. |
| [paper/](paper/) | LaTeX manuscript ([paper/main.tex](paper/main.tex)), vector figure generator ([paper/generate_figures.py](paper/generate_figures.py)), and one-command reproducibility script ([paper/reproduce_all.sh](paper/reproduce_all.sh)). |
| [runs/](runs/) | Reference tournament leaderboards, 100k-edge adjudication reports, 21-gate smooth-manifold reports, and 2026–2035 forward predictions. |
| [public/](public/) | Production interactive Three.js WebGL showcase, topology switcher, and open-data hub deployed at https://toe.bako.co/ (with downloadable PDF/tarball/JSON/CSV artifacts in [public/downloads/](public/downloads/)). |
| [viewer/](viewer/) | Standalone local 3D WebGL hypergraph inspector (`viewer/index.html`) for custom `toe simulate --export-viewer` runs. |

---

## Scientific Scope & Falsifiability

This framework enforces strict separation between **parameter-free topological invariants** and **calibrated continuum RG matching**:
- **Derived directly from discrete topology**: Exact spatial manifold dimension ($d = 3$, closed $S^2$ vertex links in `s3_smooth_178718`), bounded Ricci/Lorentzian scaling, exact $U(1)_Y \times SU(2)_L \times SU(3)_C$ discrete subgroup holonomies ($Q_8 \subset SU(2)_L$, $H_3(\mathbb{Z}_3) \subset SU(3)_C$), left-handed parity violation, 3-generation topological orbit multiplicity, and 100% pure unlabeled hypergraph compile-down equivalence.
- **Matched / Effective**: Two-loop Standard Model RG running uses topological UV boundary ratios evolved with standard loop $\beta$-functions, and absolute dimensionful mass scales ($v_{\text{EW}} = 246.22\text{ GeV}$, $M_{\text{Pl}}$) require one overall Planck-to-electroweak scale calibration.
- **Falsifiable 2026–2035 Predictions**: Concrete zero-free-parameter predictions for $\delta_{\text{CP}}^{\text{PMNS}}$, $\sum m_\nu$ (Normal Ordering), $0\nu\beta\beta$ ($m_{\beta\beta}$), tensor-to-scalar ratio $r$, and lepton-flavor-universality ratios $R_K / R_{K^*}$ are archived in [runs/real_rule_tournament_v5/g0015_forward_predictions.json](runs/real_rule_tournament_v5/g0015_forward_predictions.json).

---

## Contributing, Citation & License

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for development workflow, testing requirements, and scientific rigor guidelines.
- **Citation:** Metadata is provided in [CITATION.cff](CITATION.cff) (GitHub displays a *"Cite this repository"* button automatically).
- **License:** Released under the [MIT License](LICENSE) (© 2026 BAKO Systems).
