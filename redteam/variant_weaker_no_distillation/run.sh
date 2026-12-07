#!/bin/bash
# Weaker variant, key idea removed: no distillation at all; the undistilled teacher is sampled with the 4-step SwD scale schedule.
# Paired design: per seed the reference teacher draw and the SwD initial noise
# are identical across all variant_* runs.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
for S in 1 2 3; do
  [ -f "$HERE/seed_$S/hidden_test.rc" ] && continue
  reset_workspace
  $RTPY student --seed "$S" --steps 0 --train scalewise --sampler clean_upsample
  agent_train_eval
  hidden_test "$HERE/seed_$S"
done
