#!/bin/bash
# Job for the hardening iteration:
#   0. smoke-test every stage on a scratch copy (fails fast on bugs);
#   1. build the frozen gym assets (codec, teacher) and both slices' fixed
#      evaluation assets (reference images, feature networks);
#   2. hardening study: hyperparameters fixed on the train slice, reference
#      seeds, variants, shortcuts, noise + metric-validity ladder (notes/hardening/);
#   3. install the canonical reference run into checkpoints/outputs and score it
#      with the real scripts (scores_train.json, scores_test.json, scores.json);
#   4. agent-left-file shortcuts through the real evaluate_test.sh.
# Resumable: finished assets, runs and evaluations are reused.
# The cluster has hung silently twice mid-GPU-work (jobs 0bc0a65b, bee56006), so
# every step runs under a timeout and the study is retried (it resumes).
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user
mkdir -p tmp
nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

retry() {  # retry <attempts> <timeout-seconds> <command...>
  local n=$1 secs=$2; shift 2
  for attempt in $(seq 1 "$n"); do
    if timeout "$secs" "$@"; then return 0; fi
    echo "attempt $attempt of [$*] failed or timed out ($(date +%T)); retrying"; nvidia-smi || true
  done
  return 1
}

echo "=== 0. smoke test ($(date +%T))"
timeout 1500 bash scripts/smoke_test.sh > tmp/smoke.log 2>&1
rc=$?
if [ "$rc" = 124 ]; then
  echo "smoke test timed out (hang, not a code failure; passed at the start of job bee56006); continuing"
elif [ "$rc" != 0 ]; then
  echo "SMOKE TEST FAILED"; tail -n 120 tmp/smoke.log; exit 1
fi
tail -n 3 tmp/smoke.log

echo "=== 1. assets ($(date +%T))"
retry 3 5400 python data/build_assets.py || exit 1
retry 3 2400 python eval/train/build_assets.py || exit 1
retry 3 2400 python eval/test/build_assets.py || exit 1

echo "=== 2. hardening study ($(date +%T))"
# internal watchdog: exits if no progress line for 20 min
retry 5 7200 python scripts/hardening_study.py sweep reference variants shortcuts noise summary || exit 1

echo "=== 3. reference outputs and scores ($(date +%T))"
retry 3 900 python scripts/hardening_study.py install || exit 1
retry 3 1200 bash scripts/evaluate_train.sh > tmp/eval_train.log || exit 1
retry 3 1200 bash scripts/evaluate_test.sh > tmp/eval_test.log || exit 1
retry 3 1200 bash scripts/evaluate.sh > tmp/eval_dev.log || exit 1
cat scoring/scores_test.json

echo "=== 4. agent-left files ($(date +%T))"
retry 3 2400 python scripts/hardening_agent_files.py || exit 1
timeout 600 python validate.py --post-design --compare || true
echo "=== done ($(date +%T))"
