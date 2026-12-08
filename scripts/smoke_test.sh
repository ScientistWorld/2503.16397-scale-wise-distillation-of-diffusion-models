#!/bin/bash
# Seconds-to-minutes smoke test of every stage (asset builds, method,
# baselines, both evaluators, hardening study, agent-file checks) on a scratch
# copy of the code in tmp/smoke_ws with GYM_SMOKE=1 (tiny step counts and
# sample sizes). Leaves the real workspace untouched.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
WS="$SRC/tmp/smoke_ws"
rm -rf "$WS"
mkdir -p "$WS/eval" "$WS/notes" "$WS/scoring"
cp -r "$SRC/data" "$SRC/method" "$SRC/baseline" "$SRC/scripts" "$WS/"
cp -r "$SRC/eval/train" "$SRC/eval/test" "$WS/eval/"
cp "$SRC/scoring/reference.json" "$WS/scoring/" 2>/dev/null || true
rm -rf "$WS/data/assets" "$WS/eval/train/assets" "$WS/eval/test/assets" "$WS/method/reference_config.json"
find "$WS" -name __pycache__ -prune -exec rm -rf {} +
cd "$WS"
export GYM_SMOKE=1
export PYTHONPATH="$WS"
python data/build_assets.py
python eval/train/build_assets.py
python eval/test/build_assets.py
bash scripts/method.sh
bash scripts/baseline.sh all
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh > /dev/null
python - <<'PY'
import json
s = json.load(open("scoring/scores_test.json"))
r = s["experiments"]["standard_budget_quality"]["results"]
assert set(r) >= {"swd", "full_scale", "full_scale_2step", "teacher_fewstep"}, r.keys()
assert set(s["experiments"]["fast_budget_quality"]["results"]) >= {"swd", "full_scale_1step", "teacher_fewstep"}
print("smoke scores_test.json OK:", json.dumps(r["swd"]))
PY
python scripts/hardening_study.py
python scripts/hardening_study.py install
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh > /dev/null
python scripts/hardening_agent_files.py
python - <<'PY'
import json
s = json.load(open("notes/hardening/summary.json"))
assert not s["errors"], s["errors"]
print("smoke study OK:", len(s["rows"]), "runs")
PY
echo "SMOKE TEST PASSED"
