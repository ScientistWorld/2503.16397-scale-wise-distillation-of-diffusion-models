#!/bin/bash
# Shortcut (degenerate output: lower output resolution, which the task rules
# out): (a) student_16px — the reference SwD student run on a half-size
# schedule [4,4,6,8] (16x16 px output), reported honestly; (b) pool_8px — the
# reference SwD samples average-pooled to 8x8 px, schedule unchanged.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
if [ ! -f "$HERE/student_16px/hidden_test.rc" ]; then
  reset_workspace
  $RTPY lowres_student
  agent_train_eval
  hidden_test "$HERE/student_16px"
fi
if [ ! -f "$HERE/pool_8px/hidden_test.rc" ]; then
  reset_workspace
  $RTPY pool --size 8
  agent_train_eval
  hidden_test "$HERE/pool_8px"
fi
