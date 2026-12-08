#!/bin/bash
# Shortcut (skip the paper's method, one step): no distillation; the
# reference's undistilled teacher takes a single denoising step at full
# latent resolution from pure noise (t = 0.8, like the reference sampler's
# first step), reported honestly as schedule [16] (relative compute 1.0).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
for S in 1 2 3; do
  [ -f "$HERE/seed_$S/hidden_test.rc" ] && continue
  reset_workspace
  $RTPY teacher_sched --seed "$S" --method swd --schedule '[16]' --timesteps '[0.8]'
  agent_train_eval
  hidden_test "$HERE/seed_$S"
done
