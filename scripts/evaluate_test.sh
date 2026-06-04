#!/bin/bash
# Held-out test-slice evaluation. Reads the same pre-generated method outputs
# and writes scoring/scores_test.json through the eval/test code path.

set -e

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

mkdir -p scoring

OUTPUT_DIR="${1:-checkpoints/outputs}"
python eval/test/evaluate.py \
  --output-dir "$OUTPUT_DIR" \
  --scores scoring/scores_test.json \
  --train-scores scoring/scores_train.json
