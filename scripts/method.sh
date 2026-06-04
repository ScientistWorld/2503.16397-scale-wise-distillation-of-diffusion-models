#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

OUTPUT_DIR="checkpoints/outputs"
PREV=""
for ARG in "$@"; do
  if [ "$PREV" = "--output-dir" ]; then
    OUTPUT_DIR="$ARG"
    PREV=""
    continue
  fi
  case "$ARG" in
    --output-dir=*)
      OUTPUT_DIR="${ARG#--output-dir=}"
      ;;
    --output-dir)
      PREV="--output-dir"
      ;;
    *)
      PREV=""
      ;;
  esac
done

python method/swd.py "$@"
bash scripts/evaluate.sh "$OUTPUT_DIR"
