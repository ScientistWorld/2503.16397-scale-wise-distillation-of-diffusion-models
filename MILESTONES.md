# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopping; a smoke reproduction job is being submitted.
