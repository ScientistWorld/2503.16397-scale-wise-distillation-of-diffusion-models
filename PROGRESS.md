# Progress

## What Works

Implemented a scaled SwD reproduction environment. The method code includes a tiny teacher diffusion model, teacher-generated synthetic data, scale-wise student distillation on adjacent scale pairs, clean-prediction upsampling and re-noising at every sampling transition, and the paper's linear patch-MMD feature loss.

## Results

Job `2d3a152a-50a` failed before training with `ModuleNotFoundError: No module named 'data'` because direct script execution set Python's import path to `method/`. No reproduction metrics were produced. The import path has been fixed in method, baseline, and shell entrypoints; the next job will train teacher, SwD student, and full-scale baseline, then write `scoring/scores.json`.

## Remaining

Run the submitted smoke reproduction job, inspect scores, and iterate if SwD does not beat the full-scale baseline on compute while staying close on distribution and high-frequency metrics.

## Issues

The paper's original SDXL/SD3.5/FLUX/Wan experiments require large public diffusion models and many GPU-hours. This workspace uses a scaled tiny diffusion model to preserve the algorithmic procedure within budget.

The first submitted smoke job failed at startup due to Python path handling in the container. This was an entrypoint packaging bug, not an algorithm failure.

## Deviations from Paper

The paper distills large latent text-to-image/video diffusion models using VAE latents, LoRA adapters, and teacher-generated prompt data. This reproduction substitutes a tiny convolutional diffusion teacher/student and procedural synthetic images so the SwD training and sampling algorithm can run under the available budget. The core procedure is preserved: teacher synthetic data, adjacent scale-pair training, clean `x0` upsampling before re-noising, progressive low-to-high sampling, and teacher-feature MMD. The submitted job uses the paper's MMD-only variant rather than the DMD/GAN extensions.
