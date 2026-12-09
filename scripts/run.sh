#!/bin/bash
# Reproduce the reference end to end:
#   - build (or reuse) the frozen gym assets and both slices' evaluation assets;
#   - train the paper's method (SwD, MMD-only, LoRA student) at both budgets and
#     the baselines with method/reference_config.json;
#   - score them on the train slice (scores.json, scores_train.json) and the
#     held-out slice (scores_test.json).
# The hardening study behind HARDENING.md is scripts/hardening_study.py.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
mkdir -p tmp
nvidia-smi || true
bash scripts/reproduce.sh
bash scripts/evaluate.sh > tmp/eval_dev.log
cat scoring/scores_test.json
