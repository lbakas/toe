# Contributing to BAKO ToE

Thank you for exploring and contributing to the **BAKO ToE** computational hypergraph physics sandbox (`https://toe.bako.co`).

## Local Setup

Prerequisites:
- **Rust** (`rustup`, edition 2021+)
- **Python 3.11+**
- *Optional (macOS Apple Silicon):* `mlx>=0.20` is installed automatically for Metal GPU acceleration; CPU NumPy/SciPy fallbacks run automatically on Linux and x86_64 machines.

```bash
git clone https://github.com/lbakas/toe.git
cd toe
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]" maturin
.venv/bin/maturin develop --release
.venv/bin/pytest -v
```

## Scientific & Verification Standards

1. **Zero Threshold Gaming:** Every physics gate in `tests/test_toe_pipeline.py` is paired with an explicit negative control (e.g., `coupling="pure"` stripping gauge holonomy, `M = 0` zero-mass flat lensing, decohered classical CHSH mixtures, duplicate-tuple rules, and branched 2-complex foams on Gate 21). Any change to a probe must keep both positive benchmarks and negative controls passing cleanly.
2. **Strict Locality & Label Invariance:** Candidate rewrite rules must remain purely local (no global step clocks or vertex-ID arithmetic inside the topological rewrite rule) and pass Weisfeiler–Lehman relabeling invariance checks (`toe compile-down`).
3. **Reproducibility:** Run `./paper/reproduce_all.sh` before opening a pull request affecting physics modules, benchmark datasets, or manuscript figures.
