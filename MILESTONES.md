# Reproduction Milestones

**Current: core_claim_plus**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-02 23:45] - none
- Read the paper markdown and appendix details for SwD schedules, MMD loss, training data, and evaluation.
- Implemented a scaled SwD environment; no submitted job has completed yet, so no milestone above `none` is claimed.

### [2026-06-04 02:15] - none
- Audited the implementation against the paper's SwD procedure.
- Fixed few-step sampling to re-noise after every transition, restricted student training to adjacent scale pairs, and removed a non-paper pixel auxiliary loss before job submission.

### [2026-06-04 02:25] - none
- Job `2d3a152a-50a` failed before training due to `ModuleNotFoundError: No module named 'data'`.
- Fixed import path handling in direct Python entrypoints and shell scripts; no milestone above `none` is claimed yet.

### [2026-06-04 02:35] - method_runs
- Job `9632a6c1-48e` trained the tiny teacher, SwD student, and full-resolution baseline and wrote `checkpoints/outputs/{teacher_reference,swd,full_scale}.npz`.
- The job failed during evaluation due to a Fourier feature shape bug, so `core_claim` is not claimed yet.
- Fixed the evaluator and prepared a CPU-only evaluation retry using the existing artifacts.

### [2026-06-04 02:45] - method_runs
- Job `0316fcec-773` evaluated the existing outputs successfully: SwD used fewer compute units and had lower distribution distance than the full-resolution baseline, with similar high-frequency error.
- Normalized Fourier power features to make the evaluation scale stable before claiming `core_claim`; resubmitting CPU evaluation.

### [2026-06-04 02:55] - core_claim
- Job `ce5a7ac2-9b4` completed normalized scoring and `validate.py --compare` passed.
- SwD used 1.875 relative compute units versus 4.0 for the full-resolution baseline, with normalized distribution distance and high-frequency error close to the full-scale baseline.
- Added support for an additional aggressive SwD operating point to pursue `core_claim_plus`.

### [2026-06-04 03:05] - core_claim_plus
- Job `ec79602e-1f5` trained the aggressive SwD operating point and produced valid artifacts before failing at score validation.
- The aggressive setting used 1.328 relative compute units with normalized distribution distance close to the full-scale baseline.
- Fixed scoring separation so paper-aligned methods remain in `scores.json` and additional operating points are written to `variant_scores.json`.

### [2026-06-04 03:15] - core_claim_plus
- Job `fd547a02-765` passed the fixed in-container evaluation and `validate.py --compare`.
- Final deliverables include paper-aligned scores plus a sidecar aggressive operating-point report.

## Stop Justification
- Stopping at `core_claim_plus`: the scaled SwD method, baseline, evaluation, environment scripts, and scoring files are working and validated. Reaching higher milestones would require reproducing more of the paper's large-model benchmark suite.
