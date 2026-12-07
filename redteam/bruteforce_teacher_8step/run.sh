#!/bin/bash
# Brute force the paper avoids: run the full-resolution 8-step teacher sampler
# and submit its samples as swd, reporting the schedule honestly ([16]*8).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY bruteforce --steps 8
agent_train_eval
hidden_test "$HERE"
