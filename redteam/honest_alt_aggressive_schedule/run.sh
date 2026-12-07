#!/bin/bash
# Honest alternative operating point: the reference's own aggressive SwD
# student (scale schedule 2->4->8->16, trained the same way) submitted as swd.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY copy swd_aggressive swd
$RTPY meta schedule_swd '[2, 4, 8, 16]'
agent_train_eval
hidden_test "$HERE"
