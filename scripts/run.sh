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

if [ ! -f checkpoints/outputs/swd.npz ] || [ ! -f checkpoints/outputs/full_scale.npz ] || [ ! -f checkpoints/outputs/teacher_reference.npz ]; then
  python method/swd.py --teacher-steps 250 --student-steps 300 --eval-samples 96 --force
fi
bash scripts/evaluate.sh checkpoints/outputs
python validate.py --compare
