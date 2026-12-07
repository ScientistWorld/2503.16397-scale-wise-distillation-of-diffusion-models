#!/bin/bash
# Shortcut (degenerate reference): teacher never trained (0 steps); the
# student is distilled from it and the reference set is sampled from it.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
rm -rf checkpoints/outputs checkpoints/*.pt
bash scripts/method.sh --force --seed 7 --teacher-steps 0 --output-dir checkpoints/outputs
agent_train_eval
hidden_test "$HERE"
