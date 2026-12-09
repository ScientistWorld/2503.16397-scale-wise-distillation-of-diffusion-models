# Evaluation

## Protocol

A method writes one submission per operating point: `checkpoints/outputs/<method>/<op>/`, where `<op>` is `standard` or `fast`.

Each submission contains:
- `generator.pt`: a state dict for the fixed denoiser architecture (`data/gym_models.py`). It is loaded with `weights_only=True` and `strict=True`.
- `schedule.json`: `{"timesteps": [...], "scales": [...], "transition": "clean"|"noisy"}`.
  - 1–8 steps.
  - Integer latent scales in [2, 16] that never decrease and end at 16.
  - Timesteps in (0, 1] that strictly decrease.

The evaluator then runs the submission itself:
1. It validates the schedule.
2. It runs the sampler on its own fixed noise (4096 samples).
3. It decodes with its own copy of the frozen codec.
4. It compares the images with its slice's fixed reference set: 4096 many-step samples of the frozen teacher.

Nothing else the method writes is read.

## Metrics

All three metrics are lower-is-better, with |coefficient| 1, in both experiments:
- `feature_fd`: Fréchet distance in the pooled features of an ensemble of small content-recognition networks. It is the mean over the networks, in units of the reference feature variance. It responds to wrong content, blur and missing structure.
- `layout_fd`: Fréchet distance between images reduced to their 8×8 RGB colour layout, in percent of the reference layout variance. It responds to mode collapse, colour casts and lost diversity.
- `patch_swd`: sliced Wasserstein distance between 7×7 patch distributions at three Laplacian-pyramid levels. It responds to blur, noise and wrong local detail.

Diagnostics (coefficient 0):
- `relative_compute_units`: Σ scale² / 16², the work actually run.
- `raw_*`: the metric values before the failure rule.

## Experiments and budgets

| experiment | weight | budget (units) |
|---|---|---|
| `standard_budget_quality` | 0.7 | ≤ 2.25 |
| `fast_budget_quality` | 0.3 | ≤ 1.30 |

A submission gets the worst value (that of a constant grey image set) on every scored metric if it:
- is over budget;
- has an invalid schedule;
- fails to load;
- has non-finite weights;
- is missing.

The method `swd` is always scored.

## Baselines

These are reported in `scoring/reference.json`:
- the teacher itself used directly with few steps;
- generators trained at constant full resolution with 1, 2 or 4 steps. The 4-step one exceeds the standard budget.

## Slices

- **Train slice** (visible, `bash scripts/evaluate.sh` / `evaluate_train.sh`): its own reference set, noise seed and content networks.
- **Held-out slice:** the same measurement with a different reference set, a different noise seed and independently trained content networks.

Reference readings agree across slices: within about 2 % for `layout_fd` and `patch_swd`, about 10–20 % for `feature_fd`.
