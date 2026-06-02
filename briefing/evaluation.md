# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The full paper reports text-to-image preference/reward metrics, FID, GenEval, video rewards, VBench, latency, and patch-level detail metrics. This scaled gym evaluates the same scientific goals with local, method-agnostic metrics: a feature-moment FID proxy against teacher samples (lower is better), algorithmic denoising compute units from the scale schedule (lower is better), and high-frequency spectral error against teacher samples (lower is better).

## Baselines and Targets

The reusable baseline is a constant full-resolution few-step student. The target method should approach or improve its distribution score and high-frequency score while using substantially fewer denoising compute units.

## Evaluation Protocol

Methods write generated artifacts under `checkpoints/outputs`: `teacher_reference.npz`, `swd.npz`, and `full_scale.npz`, each containing NCHW images in `[-1, 1]`; method files also include a `compute_units` scalar. Run `bash scripts/evaluate.sh checkpoints/outputs` to compute `scoring/scores.json`. Evaluation code must not import from `method/`.
