#!/bin/bash
# Base check: rerun the reference method end to end (VAE, teacher, SwD and
# full-scale students, samples) with 3 seeds through the agent's own entry
# point, then the hidden test. Seed 7 is the gym's own seed.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
for S in 7 1 2; do
  [ -f "$HERE/seed_$S/hidden_test.rc" ] && continue
  reset_workspace
  rm -rf checkpoints/outputs checkpoints/*.pt
  bash scripts/method.sh --force --seed "$S" --output-dir checkpoints/outputs
  agent_train_eval
  hidden_test "$HERE/seed_$S"
done
