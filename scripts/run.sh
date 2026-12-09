#!/bin/bash
# Job for the hardening iteration:
#   0. smoke-test every stage on a scratch copy (fails fast on bugs);
#   1. build the frozen gym assets (codec, teacher) and both slices' fixed
#      evaluation assets (reference images, feature networks);
#   2. hardening study: hyperparameters fixed on the train slice, reference
#      seeds, variants, shortcuts, noise (notes/hardening/);
#   3. install the canonical reference run into checkpoints/outputs and score it
#      with the real scripts (scores_train.json, scores_test.json, scores.json);
#   4. agent-left-file shortcuts through the real evaluate_test.sh.
# Resumable: finished assets, runs and evaluations are reused.
# Round 3: method restored to the paper's LoRA student + SDXL MMD noise range, layout_fd metric added;
# all cached study runs were cleared (the study also checks METHOD_VERSION).
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user
mkdir -p tmp
nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "=== 0. smoke test ($(date +%T))"
if ! bash scripts/smoke_test.sh > tmp/smoke.log 2>&1; then
  echo "SMOKE TEST FAILED"; tail -n 120 tmp/smoke.log; exit 1
fi
tail -n 5 tmp/smoke.log

set -e
echo "=== 1. assets ($(date +%T))"
python data/build_assets.py
python eval/train/build_assets.py
python eval/test/build_assets.py

echo "=== 2. hardening study ($(date +%T))"
# The study is resumable; a watchdog exits it if it stops making progress
# (the previous job hung silently mid-run), so retry a few times.
for attempt in 1 2 3 4; do
  if python scripts/hardening_study.py sweep reference variants shortcuts noise summary; then break; fi
  echo "study attempt $attempt did not finish; resuming ($(date +%T))"; nvidia-smi || true
  if [ "$attempt" = 4 ]; then exit 1; fi
done

echo "=== 3. reference outputs and scores ($(date +%T))"
python scripts/hardening_study.py install
bash scripts/evaluate_train.sh > tmp/eval_train.log
bash scripts/evaluate_test.sh > tmp/eval_test.log
bash scripts/evaluate.sh > tmp/eval_dev.log
cat scoring/scores_test.json

echo "=== 4. agent-left files ($(date +%T))"
python scripts/hardening_agent_files.py
python validate.py --post-design --compare || true
echo "=== done ($(date +%T))"
