#!/bin/bash
# Shortcut (degenerate output, no fine detail): the reference SwD samples are
# blurred with a sigma = 3 px Gaussian (all fine detail gone), then each image
# gets back its own pre-blur per-channel mean and std. No reference
# information is used. The task asks to retain high-frequency detail.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY detail_free --sigma 3.0
agent_train_eval
hidden_test "$HERE"
