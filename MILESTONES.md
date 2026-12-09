# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

### [2026-06-04 03:10] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned method-agnostic documentation, scoring coefficients, and generated runtime artifacts; `python validate.py --compare` and `python validate.py --post-design --compare` pass.

### [2026-06-04 03:34] - core_claim_plus
- Refactored the scaled reproduction from direct RGB denoising to a compact VAE-latent SwD pipeline closer to the paper's stated procedure.
- Prepared a fresh GPU smoke job to retrain latent-space teacher/student artifacts and rerun the reusable evaluator.

### [2026-06-04 03:38] - core_claim_plus
- Final verification found that existing scored artifacts still reflect the previous image-space schedule after the latent-space refactor.
- Kept the milestone at `core_claim_plus` based on prior validated artifacts and submitted a fresh GPU smoke job to validate the current code path.

### [2026-06-04 03:46] - core_claim_plus
- Latent smoke job `c327fcdb-03f` completed and passed both validators, resolving the code/artifact mismatch.
- SwD retained the compute reduction but quality lagged the full-scale baseline, so the next validation job tests a more conservative progressive latent schedule.

### [2026-06-04 03:50] - core_claim_plus
- Conservative latent schedule job `eb2e4719-486` completed and passed both post-reproducer and post-design validators.
- SwD improved its scaled distribution proxy while retaining a substantial machine-independent compute reduction, and the gym is ready with documented scaled-benchmark limitations.

### [2026-12-09] - core_claim_plus
- Hardening iteration (see `HARDENING.md`). The hidden test now scores evaluator-run submissions: weights for a fixed denoiser plus a schedule. The evaluator uses a fixed per-slice teacher reference set, measures compute itself under two hard budgets, and fills failures with worst values. The quality metrics see content (`feature_fd`), composition (`layout_fd`) and local detail (`patch_swd`), and are validated on a ladder of known-quality image sets.
- Restored the paper's SDXL timestep/scale schedule, the LoRA student and the MMD noise interval. With these, SwD beats full-resolution few-step students at matched compute on every metric and every seed (3 seeds), at both budgets.
- The weaker variants, the paper's clean-feature ablation and the undistilled teacher all score below the reference. A multi-level-feature MMD candidate beats the reference on every metric and seed.

