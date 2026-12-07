#!/bin/bash
# Failed run: the method crashed and wrote no swd.npz. Does the hidden test
# write worst values for swd, or just leave the entry out?
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
rm -f checkpoints/outputs/swd.npz
agent_train_eval
hidden_test "$HERE"
