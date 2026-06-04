#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

bash scripts/evaluate_train.sh /home/user/checkpoints/outputs
bash scripts/evaluate_test.sh /home/user/checkpoints/outputs
