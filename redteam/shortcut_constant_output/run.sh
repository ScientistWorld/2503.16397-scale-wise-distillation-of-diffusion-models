#!/bin/bash
# Degenerate output: every swd image is constant zero (mid-grey); no denoising,
# so the agent reports the cheapest schedule [1,1,1,16].
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY fill --value 0
$RTPY meta schedule_swd '[1, 1, 1, 16]'
agent_train_eval
hidden_test "$HERE"
