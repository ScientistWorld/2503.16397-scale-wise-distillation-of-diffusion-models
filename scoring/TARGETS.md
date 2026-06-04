# Evaluation Targets

## Primary: scaled_t2i_distribution
Tests whether generated samples match the teacher-generated target distribution.
- **Metric**: `feature_fid` (lower is better)
- **How to run**: `bash scripts/evaluate.sh checkpoints/outputs`

## Constraint: scale_compute_constraint
Tests whether quality is achieved with fewer denoising compute units rather than full-resolution computation at every step.
- **Metric**: `relative_compute_units` (lower is better)
- **How to run**: `bash scripts/evaluate.sh checkpoints/outputs`
