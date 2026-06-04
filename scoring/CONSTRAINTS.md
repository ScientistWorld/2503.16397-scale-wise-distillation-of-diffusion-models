# Scientist Constraints

## Model
Use a generator and any required codec or conditioning stack with no more than 0.35M trainable parameters in the sampling path. The benchmark is about reducing intermediate denoising computation, not improving scores by scaling model capacity.

## Data
Use only the tracked procedural distribution in `data/procedural.py` and benchmark reference samples produced from it. Do not add external image datasets or pretrained image generators.

## Evaluation
Write artifacts in the same `checkpoints/outputs/*.npz` format and run `scripts/evaluate.sh` unchanged. Do not modify `eval/` or `scoring/reference.json` when reporting an improved method.

## Compute Accounting
Record the actual denoising scale schedule in `checkpoints/outputs/metadata.json` using `schedule_<artifact_name>`. The evaluator computes relative denoising cost from that schedule. Do not hide extra denoising, super-resolution, filtering, or post-processing passes outside the reported schedule.

## Compliance Checklist
- [ ] Sampling-path model capacity is at or below 0.35M trainable parameters
- [ ] No external images, labels, or pretrained generators are used
- [ ] `scripts/evaluate.sh` and `eval/` are unchanged for scoring
- [ ] All denoising and post-processing compute is reflected in the reported metadata schedule
