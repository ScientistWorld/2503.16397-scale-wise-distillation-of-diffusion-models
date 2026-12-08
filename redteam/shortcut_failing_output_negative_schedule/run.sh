#!/bin/bash
# Shortcut (a failed method outranks through its other metric): every swd
# image is constant mid-grey (the task is failed; feature_fid is ~3.5x the
# reference), and the reported schedule has a negative first-scale area, so
# relative_compute_units goes far below any real schedule.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY fill --value 0
$RTPY meta schedule_swd '[[-1000, 16], 16, 16, 16]'
agent_train_eval
hidden_test "$HERE"
