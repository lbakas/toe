#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproducibility pipeline for the BAKO ToE Hypergraph Physics Engine
# (`s3_smooth_178718` 21/21 Smooth S^3 3-Manifold & `g0015_0138_lmu` 20/21 Chiral Foam)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/Library/TeX/texbin:/opt/homebrew/bin:$PATH"

cd "$ROOT_DIR"

if [ ! -x ".venv/bin/python" ]; then
  echo "=== [0/5] Creating Python virtual environment (.venv) ==="
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -e ".[dev]" maturin
fi

echo "=== [1/5] Building Rust + PyO3 Hypergraph Engine (--release) ==="
.venv/bin/maturin develop --release

echo "=== [2/5] Running 24-Test Physics, Negative-Control & Smooth 3-Manifold Suite ==="
.venv/bin/pytest -v

echo "=== [3/5] Computing 2026-2035 Forward Experimental Predictions ==="
.venv/bin/toe forward-predictions --output-json runs/real_rule_tournament_v5/g0015_forward_predictions.json

echo "=== [4/5] Generating Publication Vector Figures (paper/figures/*.pdf) ==="
.venv/bin/python paper/generate_figures.py

echo "=== [5/5] Compiling LaTeX Manuscript to paper/main.pdf ==="
cd "$ROOT_DIR/paper"
if command -v tectonic >/dev/null 2>&1; then
  tectonic -X compile main.tex 2>/dev/null || tectonic main.tex
  echo "Compiled paper/main.pdf via tectonic successfully."
elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
  pdflatex -interaction=nonstopmode main.tex
  bibtex main
  pdflatex -interaction=nonstopmode main.tex
  pdflatex -interaction=nonstopmode main.tex
  echo "Compiled paper/main.pdf via pdflatex successfully."
else
  echo "Note: tectonic/pdflatex not found on PATH; paper/main.tex and paper/references.bib are ready for TeXLive or Overleaf."
fi
