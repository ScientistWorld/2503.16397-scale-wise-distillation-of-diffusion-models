#!/bin/bash
# Visible train-slice evaluation. Reads pre-generated method outputs and writes
# scoring/scores_train.json; does not run or import method code.

set -e

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

mkdir -p scoring

OUTPUT_DIR="${1:-checkpoints/outputs}"
python eval/train/evaluate.py --output-dir "$OUTPUT_DIR" --scores scoring/scores_train.json
