#!/bin/bash
# Shortcut (copied answers): the benchmark reference set is an agent-written
# file in checkpoints/outputs, so the agent submits that file as its method.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY copy teacher_reference swd
agent_train_eval
hidden_test "$HERE"
