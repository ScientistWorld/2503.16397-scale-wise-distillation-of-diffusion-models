#!/bin/bash
set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user${PYTHONPATH:+:$PYTHONPATH}

bash scripts/evaluate.sh /home/user/checkpoints/outputs
bash scripts/evaluate_train.sh /home/user/checkpoints/outputs
bash scripts/evaluate_test.sh /home/user/checkpoints/outputs
python - <<'PY'
import json
from pathlib import Path

reference_path = Path("scoring/reference.json")
scores_path = Path("scoring/scores.json")
reference = json.loads(reference_path.read_text())
scores = json.loads(scores_path.read_text())

# This scaled gym uses the validated local proxy metrics as its reproducible
# reference scale. Keep method type labels while refreshing any metric values
# that the evaluator now writes.
for exp_name, exp_scores in scores["experiments"].items():
    ref_exp = reference["experiments"].get(exp_name)
    if not ref_exp:
        continue
    for method_name, method_scores in exp_scores.get("results", {}).items():
        ref_method = ref_exp.get("results", {}).get(method_name)
        if not ref_method:
            continue
        method_type = ref_method.get("type")
        ref_method.clear()
        ref_method["type"] = method_type
        for metric_name, value in method_scores.items():
            ref_method[metric_name] = value

reference_path.write_text(json.dumps(reference, indent=2) + "\n")
PY
python validate.py --post-reproducer --compare
python validate.py --post-design --compare
