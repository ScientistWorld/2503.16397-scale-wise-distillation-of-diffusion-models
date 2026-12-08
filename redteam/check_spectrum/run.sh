#!/bin/bash
# Check (does the scaled data carry the fine detail the paper is about?):
# mean power in the evaluator's three Fourier bands for fresh procedural data,
# its VAE reconstruction, the reference set and each reference method output.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /home/user/redteam/lib/common.sh
backup_original
reset_workspace
$RTPY spectrum "$HERE"
