#!/bin/bash
# Visible train-slice evaluation. Scores every method directory under
# checkpoints/outputs/<method>/<op>/ with the eval/train code path and writes
# scoring/scores_train.json. Does not run or import method code.

set -e

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p scoring

OUTPUT_DIR="${1:-checkpoints/outputs}"
python eval/train/evaluate.py --output-dir "$OUTPUT_DIR" --scores scoring/scores_train.json
