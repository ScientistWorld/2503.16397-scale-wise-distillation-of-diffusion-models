# Evaluation Targets

Both experiments score the same thing: how close a few-step generator's samples are to the benchmark's reference distribution. The reference distribution is fixed many-step samples of the frozen teacher, owned by each evaluation slice. Each experiment has its own compute budget. All metrics are lower-is-better.

## standard_budget_quality (weight 0.7)

Sample quality when sampling costs at most **2.25** full-resolution denoiser passes.

Scored metrics (|coefficient| 1 each):
- `feature_fd`: distance in content-feature space (texture content, sharpness).
- `layout_fd`: distance between global 8×8 colour layouts (composition, colour, diversity).
- `patch_swd`: distance between local patch distributions at three scales (detail, blur, noise).

Diagnostics (coefficient 0):
- `relative_compute_units`;
- `raw_feature_fd`, `raw_layout_fd`, `raw_patch_swd`: the true values before the budget/failure rule.

## fast_budget_quality (weight 0.3)

The same three metrics when sampling costs at most **1.30** full-resolution passes: one final full-resolution pass plus a little lower-resolution work.

## Constraint (both experiments)

**The budget is enforced, not rewarded.** The evaluator runs the submitted sampler and counts the work it actually did: Σ (latent scale)² / 16². A submission over budget gets the worst value on every scored metric.

**Failures score worst on every scored metric.** The worst value is what a constant-grey image set scores. A submission fails if it is:
- missing;
- an invalid schedule;
- weights that don't load strictly;
- non-finite values;
- a non-tensor payload.

The method `swd` is always scored, so a missing `swd` submission costs the worst value.

## How to run

- `bash scripts/evaluate.sh`: development scoring on the visible train slice, written to `scoring/scores.json`.
- `bash scripts/evaluate_train.sh`: also the train slice, written to `scoring/scores_train.json`.
- Both score every `checkpoints/outputs/<method>/<standard|fast>/` directory, which holds `generator.pt` and `schedule.json` (see `briefing/evaluation.md`).
