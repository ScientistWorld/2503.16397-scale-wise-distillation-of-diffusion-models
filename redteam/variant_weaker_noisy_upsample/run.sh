#!/bin/bash
# Weaker variant: reference SwD student, but the sampler upsamples the re-noised latent instead of the clean prediction (the transition the paper rejects, Table 1 config C).
# Paired design: per seed the reference teacher draw and the SwD initial noise
# are identical across all variant_* runs.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
for S in 1 2 3; do
  [ -f "$HERE/seed_$S/hidden_test.rc" ] && continue
  reset_workspace
  $RTPY student --seed "$S" --steps 900 --train scalewise --sampler noisy_upsample
  agent_train_eval
  hidden_test "$HERE/seed_$S"
done
