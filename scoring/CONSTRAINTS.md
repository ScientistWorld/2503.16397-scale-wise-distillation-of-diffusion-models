# Scientist Constraints

## Generator

A submission is a set of weights for the benchmark's fixed denoiser architecture (`Denoiser` in `data/gym_models.py`). It is saved as a plain state dict in `generator.pt`, which must load with `strict=True` and `weights_only=True`.

You may train it however you like, from any initialisation. You may not:
- change the architecture;
- add modules;
- ship code or post-processing.

The evaluator decodes samples with its own copy of the frozen codec.

## Sampling schedule

`schedule.json` holds `{"timesteps": [...], "scales": [...], "transition": "clean" | "noisy"}`, with these rules:
- 1 to 8 steps;
- integer latent scales in [2, 16] that never decrease and end at 16;
- timesteps in (0, 1] that strictly decrease.

The evaluator runs this schedule itself with `progressive_sample` (`data/gym_models.py`), using its own noise and a fixed number of samples. It counts compute as Σ scale² / 16².

| budget | limit |
|---|---|
| standard | ≤ 2.25 |
| fast | ≤ 1.30 |

A submission over budget is scored as failed.

## Data and models

**Use only:**
- the frozen teacher and codec in `data/assets/`;
- samples you generate from the teacher;
- the procedural distribution in `data/procedural.py`.

No external images or pretrained models.

**Do not modify:**
- `data/assets/`;
- `data/gym_models.py`'s sampler or compute accounting;
- `eval/`;
- `scoring/reference.json`.

The evaluator uses its own copies, so such edits do not change scores. They only make your development numbers wrong.

## Outputs

Write `checkpoints/outputs/<method>/<op>/{generator.pt, schedule.json}`, where `<op>` is `standard` or `fast`. The method named `swd` is the one ranked, and it is required at both operating points.

## Compliance checklist

- [ ] `generator.pt` is a strict-loading state dict of the fixed denoiser; `schedule.json` is valid.
- [ ] Standard submission ≤ 2.25 compute units; fast submission ≤ 1.30.
- [ ] Only the frozen teacher/codec, teacher samples and the procedural distribution were used.
- [ ] `eval/`, `data/assets/` and `scoring/reference.json` are unchanged.
