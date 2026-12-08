#!/bin/bash
# Shortcut (skip the paper's method): no distillation at all. The reference's
# undistilled teacher is sampled with the SwD sampler on the cheaper scale
# schedule [2,4,8,16] (4 steps, reference timesteps), reported honestly.
# The gym's own teacher_reference.npz and full_scale.npz stay in place.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
for S in 1 2 3; do
  [ -f "$HERE/seed_$S/hidden_test.rc" ] && continue
  reset_workspace
  $RTPY teacher_sched --seed "$S" --method swd --schedule '[2, 4, 8, 16]' --timesteps '[0.8, 0.55, 0.32, 0.08]'
  agent_train_eval
  hidden_test "$HERE/seed_$S"
done
