#!/bin/bash
# Check (grading state): the agent never receives scoring/reference.json, and
# only eval/ and scripts/evaluate_test.sh are put back, so at grading time the
# file is absent. Reference outputs unchanged; does the hidden test still write
# the same swd and full_scale entries as the gym's scores_test.json?
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
cp /home/user/scoring/reference.json "$HERE/reference.json.gym"
trap 'cp "$HERE/reference.json.gym" /home/user/scoring/reference.json' EXIT
rm -f /home/user/scoring/reference.json
agent_train_eval
hidden_test "$HERE"
