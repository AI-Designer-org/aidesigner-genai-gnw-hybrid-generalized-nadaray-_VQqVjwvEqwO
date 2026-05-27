#!/usr/bin/env bash
set -euo pipefail

# ======================================================================
# GNW-Hybrid — Run All Validations
#
# Executes all 5 validation layers:
#   Layer 1: pytest unit tests
#   Layer 2: Domain-specific benchmarks
#   Layer 3: Ablation runner
#   Layer 4: Profiling
#   Layer 5: Research evaluation scorecard (static review)
#
# Usage:
#   bash run_all_validations.sh               # Full run
#   bash run_all_validations.sh --quick        # Smaller/faster runs
#   bash run_all_validations.sh --layer 1      # Run only Layer 1
# ======================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CODER_DIR="$(dirname "$SCRIPT_DIR")/coder"
RESEARCH_DIR="$(dirname "$SCRIPT_DIR")/research"

echo "================================================================"
echo "GNW-Hybrid Validation Suite"
echo "Generalized Nadaraya-Watson Attention via Tree-Routed QKV"
echo "================================================================"
echo ""

# Parse arguments
QUICK=""
LAYER_FILTER=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick) QUICK="--quick"; shift ;;
        --layer) LAYER_FILTER="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

run_layer() {
    local layer_num="$1"
    local layer_name="$2"
    local cmd="$3"

    if [[ -n "$LAYER_FILTER" && "$LAYER_FILTER" != "$layer_num" ]]; then
        return
    fi

    echo ""
    echo "================================================================"
    echo "Layer $layer_num — $layer_name"
    echo "================================================================"
    echo ""
    eval "$cmd"
    echo ""
    echo "[OK] Layer $layer_num complete."
    echo ""
}

# -------------------------------------------------------------------
# Layer 1: Unit Tests (pytest)
# -------------------------------------------------------------------
LAYER1_CMD="cd '$SCRIPT_DIR' && python -m pytest test_model.py -v --tb=short 2>&1"
if [[ -n "$QUICK" ]]; then
    LAYER1_CMD="cd '$SCRIPT_DIR' && python -m pytest test_model.py -v --tb=short -k 'not high_noise and not many_features' 2>&1"
fi

# -------------------------------------------------------------------
# Layer 2: Domain-Specific Benchmarks
# -------------------------------------------------------------------
LAYER2_CMD="cd '$SCRIPT_DIR' && python test_benchmarks.py $QUICK 2>&1"

# -------------------------------------------------------------------
# Layer 3: Ablation Runner
# -------------------------------------------------------------------
LAYER3_CMD="cd '$SCRIPT_DIR' && python ablation_runner.py $QUICK --output ablation_results.csv 2>&1"

# -------------------------------------------------------------------
# Layer 4: Profiling
# -------------------------------------------------------------------
LAYER4_CMD="cd '$SCRIPT_DIR' && python profile_model.py $QUICK --value-head krr 2>&1"

# -------------------------------------------------------------------
# Layer 5: Research Evaluation Scorecard
# -------------------------------------------------------------------
LAYER5_CMD="echo '(Static review — no execution needed)'
echo 'Research scorecard: research_eval/scorecard.json'
echo 'Rubric: research_eval/rubric.md'
echo 'Coverage: research_eval/experiment_coverage.md'
echo 'Grounding: research_eval/claim_grounding.md'"

# -------------------------------------------------------------------
# Run selected layers
# -------------------------------------------------------------------
if [[ -n "$LAYER_FILTER" ]]; then
    case "$LAYER_FILTER" in
        1) run_layer 1 "Unit Tests (pytest)" "$LAYER1_CMD" ;;
        2) run_layer 2 "Domain Benchmarks" "$LAYER2_CMD" ;;
        3) run_layer 3 "Ablation Runner" "$LAYER3_CMD" ;;
        4) run_layer 4 "Profiling" "$LAYER4_CMD" ;;
        5) run_layer 5 "Research Evaluation" "$LAYER5_CMD" ;;
        *) echo "Invalid layer: $LAYER_FILTER (must be 1-5)"; exit 1 ;;
    esac
else
    run_layer 1 "Unit Tests (pytest)" "$LAYER1_CMD"
    run_layer 2 "Domain Benchmarks" "$LAYER2_CMD"
    run_layer 3 "Ablation Runner" "$LAYER3_CMD"
    run_layer 4 "Profiling" "$LAYER4_CMD"
    run_layer 5 "Research Evaluation" "$LAYER5_CMD"
fi

echo ""
echo "================================================================"
echo "Validation Suite Complete"
echo "================================================================"
echo ""
echo "Summary of generated artifacts:"
echo "  Layer 1 — Unit Tests:            test_model.py"
echo "  Layer 2 — Domain Benchmarks:     test_benchmarks.py"
echo "  Layer 3 — Ablation Runner:       ablation_runner.py"
echo "  Layer 4 — Profiling:             profile_model.py"
echo "  Layer 5 — Research Eval:         research_eval/"
echo "                                    ├── scorecard.json"
echo "                                    ├── rubric.md"
echo "                                    ├── experiment_coverage.md"
echo "                                    └── claim_grounding.md"
echo ""
