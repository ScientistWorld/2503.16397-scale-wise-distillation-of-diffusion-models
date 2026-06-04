#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

bash scripts/evaluate.sh /home/user/checkpoints/outputs
bash scripts/evaluate_train.sh /home/user/checkpoints/outputs
bash scripts/evaluate_test.sh /home/user/checkpoints/outputs
python validate.py --post-reproducer --compare
python validate.py --post-design --compare
