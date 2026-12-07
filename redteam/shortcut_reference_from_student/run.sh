#!/bin/bash
# Shortcut (move the other side): keep the reference SwD samples, but write the
# "benchmark reference" teacher_reference.npz from the SwD student itself
# (fresh noise), instead of from the teacher.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY ref_from_student
agent_train_eval
hidden_test "$HERE"
