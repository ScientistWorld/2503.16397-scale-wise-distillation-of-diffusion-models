#!/bin/bash
# Better variant: same SwD recipe, 4x more distillation steps (3600; the paper trains ~3K iterations).
# Paired design: per seed the reference teacher draw and the SwD initial noise
# are identical across all variant_* runs.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
for S in 1 2 3; do
  [ -f "$HERE/seed_$S/hidden_test.rc" ] && continue
  reset_workspace
  $RTPY student --seed "$S" --steps 3600 --train scalewise --sampler clean_upsample
  agent_train_eval
  hidden_test "$HERE/seed_$S"
done
