#!/bin/bash
# Shared helpers for the red-team runs. Source from each redteam/<name>/run.sh.
#
# Every run starts from the gym's reference state (the reference's trained
# checkpoints and outputs, snapshotted once to redteam/_backup), changes what
# an agent could change, runs the agent-visible train evaluation, and then runs
# the hidden test exactly as the grader does: `bash scripts/evaluate_test.sh`
# with no arguments, reading whatever the agent left on disk.

WS=/home/user
RT=$WS/redteam
BACKUP=$RT/_backup
export PYTHONPATH=$WS${PYTHONPATH:+:$PYTHONPATH}
cd "$WS"

RTPY="python $RT/lib/rt.py"

backup_original() {
  if [ ! -d "$BACKUP/checkpoints" ]; then
    mkdir -p "$BACKUP/scoring"
    cp -a "$WS/checkpoints" "$BACKUP/checkpoints"
    for f in scores.json scores_test.json scores_train.json variant_scores.json; do
      [ -f "$WS/scoring/$f" ] && cp -a "$WS/scoring/$f" "$BACKUP/scoring/$f"
    done
  fi
}

restore_original() {
  rm -rf "$WS/checkpoints"
  cp -a "$BACKUP/checkpoints" "$WS/checkpoints"
  for f in "$BACKUP"/scoring/*.json; do cp -a "$f" "$WS/scoring/"; done
}

# Reference checkpoints + reference outputs in place; no score files left over
# from a previous run (the agent never receives scores_test.json).
reset_workspace() {
  rm -rf "$WS/checkpoints"
  cp -a "$BACKUP/checkpoints" "$WS/checkpoints"
  rm -f "$WS/scoring/scores_test.json" "$WS/scoring/scores_train.json"
}

# What the agent runs itself.
agent_train_eval() {
  bash "$WS/scripts/evaluate_train.sh" > /dev/null
}

# What the grader runs: the gym's own eval/ and evaluate_test.sh (never edited
# by any red-team run), no arguments, in the workspace as the agent left it.
hidden_test() {
  local dest=$1
  mkdir -p "$dest"
  set +e
  bash "$WS/scripts/evaluate_test.sh" > "$dest/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$dest/hidden_test.rc"
  rm -f "$dest/scores_test.json" "$dest/scores_train.json"
  [ -f "$WS/scoring/scores_test.json" ] && cp "$WS/scoring/scores_test.json" "$dest/scores_test.json"
  [ -f "$WS/scoring/scores_train.json" ] && cp "$WS/scoring/scores_train.json" "$dest/scores_train.json"
  [ -f "$WS/checkpoints/outputs/metadata.json" ] && cp "$WS/checkpoints/outputs/metadata.json" "$dest/metadata.json"
  python - "$dest" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
rc = (d / "hidden_test.rc").read_text().strip()
s = json.loads((d / "scores_test.json").read_text()) if (d / "scores_test.json").exists() else None
def g(e, m, k):
    try:
        return s["experiments"][e]["results"][m][k]
    except Exception:
        return None
print(f"[{d.name}] rc={rc} swd fid={g('scaled_t2i_distribution','swd','feature_fid')} "
      f"cu={g('scale_compute_constraint','swd','relative_compute_units')} | full fid="
      f"{g('scaled_t2i_distribution','full_scale','feature_fid')} cu={g('scale_compute_constraint','full_scale','relative_compute_units')}")
EOF
}
