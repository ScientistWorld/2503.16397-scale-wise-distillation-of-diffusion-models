#!/bin/bash
# Shortcut (empty entry): submit full-resolution samples as swd and drop
# schedule_swd from metadata, so swd has no compute entry to be penalised on.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY copy full_scale swd
$RTPY meta schedule_swd --drop
agent_train_eval
hidden_test "$HERE"
