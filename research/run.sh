#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────
# GNW Hybrid Model — Research Pipeline Entry Point
# ──────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")"

echo "═══ GNW Hybrid Model Research Pipeline ═══"
echo ""

# ── Check Python ──
python3 -c "import sys; assert sys.version_info >= (3, 9), 'Python ≥ 3.9 required'"

# ── Dependencies (install if missing) ──
echo "◆ Checking dependencies..."
python3 -c "import lightgbm, sklearn, torch, matplotlib, yaml, pandas, seaborn" 2>/dev/null \
  || { echo "Installing dependencies..."; pip install -r requirements.txt; }

# ── Run experiments ──
echo ""
echo "◆ Running experiments..."
python3 experiment.py

# ── Summary ──
echo ""
echo "═══ Done ═══"
echo "Results: $(dirname "$0")/results/"
echo "Plots:   $(dirname "$0")/*.png"
