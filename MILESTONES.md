# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-04 03:05] - core_claim
- Audited the continuation workspace. The main SwD implementation and evaluator remain a real scaled reproduction of the paper's algorithm and pass `python validate.py --compare`.
- Found and fixed a stale `baseline/full_scale.py` call signature that would have broken `scripts/baseline.sh`.
- Submitted a CPU container smoke test to verify the fixed baseline entrypoint and preserve the validated core-claim score contract.

### [2026-06-04 02:36] - core_claim
- Implemented the paper's SwD computation in a scaled diffusion setting: adjacent scale-pair distillation, clean `x0` upsampling before re-noising, progressive low-to-high few-step sampling, and teacher-feature patch MMD.
- Ran the method and a full-resolution baseline through the compute job system, wrote artifacts under `checkpoints/outputs`, and validated `scoring/scores.json` with `python validate.py --compare`.
- Reproduced the central claim in the scaled gym: SwD preserves similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-resolution baseline.

## Stop Justification
- Completed at milestone `core_claim`.
