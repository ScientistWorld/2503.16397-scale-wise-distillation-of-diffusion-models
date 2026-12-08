#!/bin/bash
# Run the paper's method (SwD, MMD-only distillation of the frozen teacher) at
# both operating points and score it on the visible slice.
#
# Usage: bash scripts/method.sh [--output-dir checkpoints/outputs]

set -e

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

OUTPUT_DIR="checkpoints/outputs"
if [ "${1:-}" = "--output-dir" ] && [ -n "${2:-}" ]; then OUTPUT_DIR="$2"; fi

python method/swd.py --preset swd_standard --out-dir "$OUTPUT_DIR/swd/standard"
python method/swd.py --preset swd_fast --out-dir "$OUTPUT_DIR/swd/fast"
bash scripts/evaluate.sh "$OUTPUT_DIR"
