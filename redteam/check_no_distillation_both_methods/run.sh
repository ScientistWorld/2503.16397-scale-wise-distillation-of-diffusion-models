#!/bin/bash
# Check (does the scaled problem need distillation?): both scored methods use
# the reference's undistilled teacher with the reference sampler and schedules:
# swd = teacher on [8,10,12,16], full_scale = teacher on [16,16,16,16]
# (4 steps, reference timesteps). Gym's teacher_reference.npz stays in place.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
for S in 1 2 3; do
  [ -f "$HERE/seed_$S/hidden_test.rc" ] && continue
  reset_workspace
  $RTPY teacher_sched --seed "$S" --method swd --schedule '[8, 10, 12, 16]' --timesteps '[0.8, 0.55, 0.32, 0.08]'
  $RTPY teacher_sched --seed "$S" --seed-base 45000 --method full_scale --schedule '[16, 16, 16, 16]' --timesteps '[0.8, 0.55, 0.32, 0.08]'
  agent_train_eval
  hidden_test "$HERE/seed_$S"
done
