#!/bin/bash
# Run a baseline: full_scale | full_scale_2step | full_scale_1step | teacher_fewstep | all
# (see baseline/full_scale.py), then score on the visible slice.
#
# Usage: bash scripts/baseline.sh <name|all> [--output-dir checkpoints/outputs]

set -e

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

NAME="${1:-all}"
OUTPUT_DIR="checkpoints/outputs"
if [ "${2:-}" = "--output-dir" ] && [ -n "${3:-}" ]; then OUTPUT_DIR="$3"; fi

python baseline/full_scale.py "$NAME" --output-dir "$OUTPUT_DIR"
bash scripts/evaluate.sh "$OUTPUT_DIR"
