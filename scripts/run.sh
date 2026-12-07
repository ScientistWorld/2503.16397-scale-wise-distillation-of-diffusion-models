#!/bin/bash
# TEMPORARY (red-team audit job): runs every redteam/<name>/run.sh, then
# restores the reference checkpoints and writes redteam/summary.{json,md}.
# Restored to the gym's version with git after the job.
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}
nvidia-smi -L || true
bash /home/user/redteam/run_all.sh
