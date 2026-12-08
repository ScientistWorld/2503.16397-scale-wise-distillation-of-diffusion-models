#!/bin/bash
# Standard evaluation entry point for development: scores every submission
# under the given outputs directory on the visible train slice and writes
# scoring/scores.json. Uses only code in eval/ (never method/).
#
# Submission format (one directory per method and operating point):
#   <outputs>/<method>/<op>/generator.pt   state dict of the fixed generator architecture
#   <outputs>/<method>/<op>/schedule.json  {"timesteps": [...], "scales": [...], "transition": "clean"}
# with <op> in {standard (cost <= 2.25), fast (cost <= 1.30)}.
#
# Usage: bash scripts/evaluate.sh [outputs_dir]

set -e

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p scoring

OUTPUT_DIR="${1:-checkpoints/outputs}"
python eval/train/evaluate.py --output-dir "$OUTPUT_DIR" --scores scoring/scores.json
