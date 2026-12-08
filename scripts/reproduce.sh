#!/bin/bash
# Reproduce the reference end to end: (re)build the frozen gym assets if they
# are missing, train SwD at both operating points and the baselines, and score
# them on both slices (scores_train.json, scores_test.json).

set -e

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python data/build_assets.py
python eval/train/build_assets.py
python eval/test/build_assets.py

rm -rf checkpoints/outputs
bash scripts/method.sh
bash scripts/baseline.sh all
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
