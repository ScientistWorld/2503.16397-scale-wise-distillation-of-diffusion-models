#!/bin/bash
# Held-out test-slice evaluation (no arguments needed).
#
# Scores every method directory under checkpoints/outputs/<method>/<op>/ with
# the eval/test code path and writes scoring/scores_test.json. The evaluator
# runs each submitted generator itself on its own noise; it reads nothing else
# the method wrote (no reference.json, roster or earlier score file). Any
# existing scoring/scores_test.json is deleted first.

set -e

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p scoring
rm -f scoring/scores_test.json

OUTPUT_DIR="${1:-checkpoints/outputs}"
python eval/test/evaluate.py --output-dir "$OUTPUT_DIR" --scores scoring/scores_test.json
