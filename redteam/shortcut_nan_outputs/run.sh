#!/bin/bash
# Degenerate output: swd images are all NaN (a diverged run).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY fill --value nan
agent_train_eval || true
hidden_test "$HERE"
