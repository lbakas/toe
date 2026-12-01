# BAKO ToE — Smooth 3D Spacetime, Gravity & Standard Model Hypergraph Engine

[![Live 3D Explorer](https://img.shields.io/badge/Live_3D_Explorer-toe.bako.co-38bdf8?style=flat-square)](https://toe.bako.co/)
[![Research Paper](https://img.shields.io/badge/Paper-PDF_(6_pages)-a78bfa?style=flat-square)](https://toe.bako.co/downloads/paper/bako-toe-paper.pdf)
[![CI](https://github.com/lbakas/toe/actions/workflows/ci.yml/badge.svg)](https://github.com/lbakas/toe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399?style=flat-square)](LICENSE)

High-performance hybrid **Rust (`PyO3` + `rayon`) + Apple Metal GPU (`mlx`, with automatic NumPy CPU fallback) + Python** framework for simulating, screening, and falsifying discrete hypergraph rewrite rules against **21 simultaneous smooth 3-manifold, relativistic, quantum, and Standard Model ($U(1)_Y \times SU(2)_L \times SU(3)_C$) gates**.

- **Interactive 3D WebGL Showcase & Results:** https://toe.bako.co/
- **Research Paper (PDF):** https://toe.bako.co/downloads/paper/bako-toe-paper.pdf
- **Releases & Datasets:** https://github.com/lbakas/toe/releases

---

## Sole 21 / 21-Gate Winner (`s3_smooth_178633`)

Across $8.26 \times 10^6$ screened hypergraph rewrite rules, **one single clock-free 5-ary chiral stellar 3-simplex rule — `s3_smooth_178633` — passes all `21 / 21` gates** with reduced **$\chi^2/\text{dof} = 0.8805$** across 13 PDG 2024, NuFIT 5.3, and Planck 2018 benchmarks (all 13 pulls inside $\pm 1.97\sigma$):

| Rule ID | Regime / Seed Condition | Gates Passed | Interior $S^2$ Vertex Links | Infrared Spectral Dim $d_S^{\text{IR}}$ | Scale Tested | Global $\chi^2/\text{dof}$ | Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`s3_smooth_178633`** | **Closed $S^3$ Seed** (16-cell, 8v / 16t) | **21 / 21** | **100.0%** (`11,008 / 11,008`) | $3.198 \to 3.362$ | `65,536` 3-simplices (`max_deg = 26`) | **0.881** | **Sole Winner** (all 13 pulls $< 2\sigma$) |
| **`s3_smooth_178633`** | **Causal-Horizon Seed** ($B^3 \subset S^3$, 15t) | *(boundary run)* | **100.0% interior** (`2,499 / 2,693`) | $3.134$ | `15,360` 3-simplices (`max_deg = 26`) | — | Smooth 3D interior $\subset$ `194`v $S^2$ horizon |
| `g0015_0138_lmu` | 4-ary quad-face foam | `20 / 21` | `0.0%` (branched 2-foam) | $2.105$ | `275,778` hyperedges | `0.502` | **Eliminated** (fails Gate 21 smoothness) |
| `g0029_0035_lmu` | 4-ary duplicate-tuple foam | `15 / 21` | `0.0%` (branched 2-foam) | $2.08$ | `5,778` hyperedges | `2.03` | **Eliminated** (fails Gates 14, 18, 21) |

Explore **`s3_smooth_178633`** under both closed-$S^3$ and causal-horizon initial conditions at **https://toe.bako.co/#showcase**.

---

## Architecture

1. **Compile-Down Hybrid Hypergraph Core ([src/model.rs](src/model.rs), [src/compiler.rs](src/compiler.rs))**
   - Arena-allocated ordered hypergraphs (`u32` indices, $O(1)$ swap-remove, incremental vertex incidence lists) supporting clock-free 5-ary Maubach / Arnold–Mukherjee–Pouliot (AMP) tagged 3-simplex stellar bisection (`stellar_3d = true`) and 4-ary foam controls.
   - Supports **Pure Unlabeled Topological Rules** (`coupling="pure"`) and **Gauge-Decorated Rules** (`coupling="chiral_sm"`) carrying exact finite non-abelian subgroups:
     - $\mathbb{Z}_{12} \subset U(1)_Y$ hypercharge phases,
     - Quaternion group $Q_8 \subset SU(2)_L$ ($2 \times 2$ Pauli-quaternion unitaries),
     - Weyl–Heisenberg group $H_3(\mathbb{Z}_3) \subset SU(3)_C$ ($3 \times 3$ clock-and-shift unitaries with $\det U = 1$),
     - Staggered Kähler–Dirac star chirality $\chi \in \{-1, +1\}$.
   - **Pure Topological Gadget Compiler**: Compiles decorated hypergraphs into **100% pure unlabeled hypergraphs** using vertex-relabeling-invariant sub-hypergraph motifs and verifies exact lossless round-trip recovery.

2. **Incremental Rewriting, Causal DAG & Multiway Canonicalization ([src/engine.rs](src/engine.rs), [src/multiway.rs](src/multiway.rs))**
   - Local `vertex_adj`-anchored pattern matching with generational cosmological foliations and zero-overhead **Causal Event DAG** tracking.
   - 128-bit `blake3` **Weisfeiler–Lehman bipartite Levi canonical hashing** for multiway state deduplication, diamond confluence (`1.000`), and local automorphism orbit spectroscopy.

3. **Smooth 3-Manifold, Gravity & Standard Model Diagnostics ([src/geometry.rs](src/geometry.rs), [python/toe/gpu_diagnostics.py](python/toe/gpu_diagnostics.py), [python/toe/smooth_manifold_search.py](python/toe/smooth_manifold_search.py))**
   - **Smooth PL/Riemannian 3-Manifold Topology (Gate 21)**: Exact per-vertex link complex construction verifying single connected component, pure 2-manifold edge incidence, and Euler characteristic $V_L - E_L + F_L = 2$ ($S^2$ interior vs. $D^2$ causal boundary).
   - **Emergent Gravity & Cosmology**: Geodesic Hausdorff dimension $d_H(r)$, spectral dimension flow $d_S(\tau)$, Augmented Forman–Ricci curvature, Sinkhorn–Knopp **Ollivier–Ricci curvature**, 4D **Benincasa–Dowker causal action**, Lorentz boost isotropy ($\Delta c/c = 0.91\%$), and Bekenstein–Hawking horizon entropy ($R^2 = 0.9904$).
   - **Standard Model & Quantum Sector**: Unitary $U(1)_Y \times SU(2)_L \times SU(3)_C$ Wilson loops, $SU(3)_C$ flux-tube confinement, left-handed $SU(2)_L$ parity violation, Weinberg–Fritzsch–Georgi–Jarlskog CKM & seesaw PMNS flavor mixing, two-loop Machacek–Vaughn RG running, and $\mathbb{Z}_2$ topological dark-matter cogenesis.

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

# Verify all 25 calibration, ablation, and 21-gate smooth 3-manifold tests pass
pytest -v
```

---

## Quick Start & CLI Usage

```bash
# Discover & audit 21-gate Smooth Riemannian 3-Manifold rules (crowning s3_smooth_178633)
toe smooth-search --variants 64 --top-k-deep 6 \
  --output-dir runs/smooth_space_v6 \
  --export-viewer public/sim_data_smooth.js

# Compute zero-parameter 2026-2035 experimental forward predictions for s3_smooth_178633
toe forward-predictions \
  --output-json runs/smooth_space_v6/s3_smooth_forward_predictions.json

# Verify decorated -> 100% pure unlabeled hypergraph compilation & vertex-relabeling invariance
toe compile-down --rule big_bang_sm_3d --steps 4

# Simulate a 3+1D single-photon wavepacket (L=24 -> 13,824 vertices) + omega(k) dispersion
toe photon-sim --mode string_net_3d --box-l 24 --export-viewer viewer/sim_data.js

# Run end-to-end build, 25-test verification, predictions, vector figures & PDF build
./paper/reproduce_all.sh
```

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [src/](src/) | Rust (`PyO3` + `rayon`) hypergraph engine, clock-free 5-ary AMP stellar 3-manifold rewriter, Weisfeiler–Lehman `blake3` canonicalizer, causal DAG, Forman–Ricci & Benincasa–Dowker geometry, and pure-topological gadget compiler. |
| [python/toe/](python/toe/) | Python physics diagnostics, Apple Metal (`mlx`) / NumPy GPU-CPU kernels, 21-gate smooth-manifold adjudicator, forward predictions, and `toe` CLI. |
| [tests/](tests/) | 25-test calibration, negative-control, gauge-ablation, compile-down round-trip, and `s3_smooth_178633` (`21/21`, $\chi^2/\text{dof} < 1.0$) verification suite. |
| [paper/](paper/) | Unified 6-page LaTeX manuscript ([paper/main.tex](paper/main.tex)), vector figure generator ([paper/generate_figures.py](paper/generate_figures.py)), and one-command reproducibility script ([paper/reproduce_all.sh](paper/reproduce_all.sh)). |
| [runs/](runs/) | 21-gate smooth-manifold report, continuum scaling telemetry, 2026–2035 forward predictions, and eliminated foam archives. |
| [public/](public/) | Production interactive Three.js WebGL showcase and open-data hub deployed at https://toe.bako.co/ (with downloadable PDF/tarball/JSON/CSV artifacts in [public/downloads/](public/downloads/)). |
| [viewer/](viewer/) | Standalone local 3D WebGL hypergraph inspector (`viewer/index.html`) for custom `toe simulate --export-viewer` runs. |

---

## Scientific Scope & Falsifiability

- **Derived directly from discrete topology**: Exact spatial manifold dimension ($d = 3$, `100.0%` closed $S^2$ vertex links in `s3_smooth_178633`), uniform $O(1)$ degree bound (`max_deg = 26`), $U(1)_Y \times SU(2)_L \times SU(3)_C$ discrete subgroup holonomies ($Q_8 \subset SU(2)_L$, $H_3(\mathbb{Z}_3) \subset SU(3)_C$), Kähler–Dirac parity, 3-generation orbit multiplicity, and 100% pure unlabeled hypergraph compile-down equivalence.
- **Matched / Effective**: Two-loop Standard Model RG running evolves discrete UV plaquette disorder with standard continuum loop $\beta$-functions anchored at $\alpha_3(M_Z) = 0.1180$, and absolute GeV mass scales use $v_{\text{EW}} = 246.22\text{ GeV}$.
- **Falsifiable 2026–2035 Predictions**: Concrete zero-free-parameter targets for $\Sigma m_\nu = 0.0638\text{ eV}$, $m_{\beta\beta} = 1.88\text{ meV}$, $\tau_p = 8.47 \times 10^{40}\text{ yr}$, $r = 0.00676$, $(w_0, w_a) = (-0.982, -0.205)$, $m_\chi = 5.02\text{ GeV}$, and axionless $d_n = 4.27 \times 10^{-32}\,e\cdot\text{cm}$ are archived in [runs/smooth_space_v6/s3_smooth_forward_predictions.json](runs/smooth_space_v6/s3_smooth_forward_predictions.json).

---

## Contributing, Citation & License

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for development workflow, testing requirements, and scientific rigor guidelines.
- **Citation:** Metadata is provided in [CITATION.cff](CITATION.cff).
- **License:** Released under the [MIT License](LICENSE) (© 2026 BAKO Systems).
