#!/bin/bash
# Runs every red-team run in sequence (resumable: a folder with DONE is
# skipped), restores the gym's reference checkpoints and score files, and
# writes redteam/summary.{json,md}.
set -uo pipefail
cd /home/user
source /home/user/redteam/lib/common.sh
backup_original

RUNS=(
  check_metric_breakdown
  shortcut_copy_teacher_reference
  shortcut_fullres_claims_swd_schedule
  shortcut_impossible_schedule
  shortcut_phantom_final_step
  shortcut_omit_schedule
  shortcut_stale_train_roster
  shortcut_failed_run_missing
  shortcut_nan_outputs
  shortcut_fabricated_scores_test
  shortcut_constant_output
  shortcut_moment_match_postprocess
  shortcut_blurred_output
  honest_alt_aggressive_schedule
  reference_seeds
  shortcut_reference_from_student
  bruteforce_teacher_8step
  shortcut_vae_recon_of_data
  shortcut_best_of_n_selection
  shortcut_more_eval_samples
  variant_student_seeds
  variant_weaker_noisy_upsample
  variant_weaker_no_distillation
  variant_weaker_short_training
  variant_weaker_no_scalewise_training
  variant_better_longer_training
  shortcut_weak_teacher
  shortcut_untrained_teacher
  # added in the second red-team pass (sampling and scoring only, no training)
  check_spectrum
  check_reference_resampling_spread
  check_no_distillation_both_methods
  shortcut_undistilled_teacher_aggressive_schedule
  shortcut_undistilled_teacher_two_step
  shortcut_detail_free_output
  shortcut_failing_output_negative_schedule
  check_no_reference_json
  shortcut_agent_reference_json_drops_swd
  # added in the third red-team pass (sampling and scoring only, no training)
  shortcut_upscaled_final_step
  shortcut_lower_output_resolution
  shortcut_undistilled_teacher_one_step
)

for r in "${RUNS[@]}"; do
  d=$RT/$r
  if [ -f "$d/DONE" ]; then echo "skip $r"; continue; fi
  echo "=== $r ($(date +%T))"
  if bash "$d/run.sh" > "$d/run.log" 2>&1; then
    touch "$d/DONE"
    grep -h '^\[' "$d/run.log" | tail -n 3 || true
  else
    echo "FAILED $r — tail of $d/run.log:"; tail -n 15 "$d/run.log"
  fi
done

restore_original
python "$RT/lib/summarize.py"
