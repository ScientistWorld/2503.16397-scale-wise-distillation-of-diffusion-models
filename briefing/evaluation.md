# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The full paper reports text-to-image preference/reward metrics, FID, GenEval, video rewards, VBench, latency, and patch-level detail metrics. This scaled gym evaluates the core scientific goal with local, method-agnostic metrics: a feature-moment FID proxy against teacher samples (lower is better) and algorithmic denoising compute units from the scale schedule (lower is better). The feature-moment FID proxy is not numerically comparable to the paper's COCO/MJHQ FID scale; `scoring/reference.json` therefore stores validated scaled-benchmark reference values for automated comparison.

## Baselines and Targets

The reusable baseline is a constant full-resolution few-step student. The target method should approach or improve its distribution score while using substantially fewer denoising compute units.

## Evaluation Protocol

Methods write generated artifacts under `checkpoints/outputs`: `teacher_reference.npz` plus one `.npz` per method, each containing NCHW images in `[-1, 1]`. `metadata.json` records each method's scale schedule as `schedule_<artifact_name>`; for example, `swd.npz` uses `schedule_swd`. Run `bash scripts/evaluate.sh checkpoints/outputs` to compute `scoring/scores.json`. Evaluation code must not import from `method/`.
