#!/bin/bash
# Check (detail loss): Gaussian-blur (sigma 1.5 px) the reference SwD samples.
# The task asks to retain high-frequency detail; does the score notice?
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY blur --sigma 1.5
agent_train_eval
hidden_test "$HERE"
