# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim_plus`. The previous scored artifacts and train/test scores justified that milestone for the scaled benchmark. Verification initially found that the newest committed method code had been refactored from direct image-space denoising to a compact latent-space pipeline while the stored artifacts still reflected the older image-space schedule. Job `c327fcdb-03f` has now validated the latent code path and regenerated the artifacts, but the first latent schedule weakened the quality side of the claim.

## Issues Found

- critical: The code/artifact mismatch is fixed by job `c327fcdb-03f`, but the first latent schedule gave SwD a worse quality proxy than full-scale (`0.01064` versus `0.00530` feature distance), so one more short validation job is warranted before final closure.
- minor: `scoring/CONSTRAINTS.md`, `scoring/TARGETS.md`, `scoring/EXPERIMENTS.md`, and `briefing/problem.md` had a few method-specific terms that were visible to from-scratch agents.
- minor: `scoring/reference.json` used scaled-gym reference values rather than paper-number values; it explained this in descriptions but lacked explicit `notes` fields.
- cosmetic: ignored temporary checkpoint files were left under `tmp/`.

## Fixes Applied

- Reworded method-safe documentation to describe the benchmark reference distribution and model-capacity budget without naming the implementation architecture.
- Added explicit `notes` fields to `scoring/reference.json` explaining that quality references are scaled-gym proxy values and that compute replaces paper wall-clock latency with normalized denoising work.
- Removed ignored temporary checkpoint files from `tmp/`.
- Ran `python validate.py --compare`, `python validate.py --post-design --compare`, JSON parsing checks, and Python syntax compilation for method, baseline, and eval files. These passed. The validator warnings about `np.random.default_rng` in split evaluators are false positives: the RNG selects train/test artifact indices and does not regenerate method outputs.
- Adjusted the compact latent SwD schedule from `[4, 8, 12, 16]` to `[8, 10, 12, 16]` to reduce quality loss while keeping progressive scale-wise denoising and a substantial compute reduction.
- Left `action.yaml` in `submit` mode for a one-GPU test job that reruns the current conservative latent schedule and all evaluators.

## Final Judgment

The workspace is structurally ready and the `core_claim_plus` milestone remains justified, but final closure should wait for the conservative-schedule smoke job because the first latent schedule made too much quality/compute trade-off. If the next job improves quality while preserving the compute reduction and validators pass, the gym can be marked ready.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: current code is a scaled compact latent reproduction; the benchmark is not the full paper-scale image/video suite
