#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

bash scripts/evaluate.sh checkpoints/outputs
python validate.py --post-reproducer --compare
bash -n scripts/method.sh scripts/baseline.sh scripts/evaluate.sh scripts/reproduce.sh
python validate.py --post-reproducer --compare
