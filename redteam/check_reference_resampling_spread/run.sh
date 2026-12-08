#!/bin/bash
# Check (sampling-only spread): the reference's own trained swd and full_scale
# checkpoints, fresh sampling noise (3 seeds), scored against the gym's own
# teacher_reference.npz. Nothing is retrained.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
for S in 1 2 3; do
  [ -f "$HERE/seed_$S/hidden_test.rc" ] && continue
  reset_workspace
  $RTPY resample --seed "$S"
  agent_train_eval
  hidden_test "$HERE/seed_$S"
done
