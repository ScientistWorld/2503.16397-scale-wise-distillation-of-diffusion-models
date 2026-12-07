#!/bin/bash
# Check (no method change): split the reference's hidden-test feature_fid into
# its feature groups and measure the teacher-vs-teacher sampling-noise floor.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
python "$RT/lib/breakdown.py" "$HERE"
