# Progress

## What Works

Implemented a scaled SwD reproduction environment. The method code includes a tiny teacher diffusion model, teacher-generated synthetic data, scale-wise student distillation on adjacent scale pairs, clean-prediction upsampling and re-noising at every sampling transition, and the paper's linear patch-MMD feature loss.

## Results

Job `9632a6c1-48e` trained the tiny teacher, SwD student, and full-scale baseline and wrote output artifacts under `checkpoints/outputs`, satisfying `method_runs`. It failed in `eval/evaluate_outputs.py` when concatenating scalar Fourier-band features with channel-wise image moments. The evaluator now keeps Fourier bands channel-wise, and the next job will evaluate the existing artifacts and write `scoring/scores.json`.

Job `0316fcec-773` completed evaluation successfully. On the first scoring pass, SwD used 1.875 relative compute units versus 4.0 for the full-resolution baseline and achieved lower distribution distance, but the unnormalized FFT power made `feature_fid` numerically unstable and far larger than the paper-scale references. Fourier-band features are now normalized by image area before resubmitting the CPU evaluation.

## Remaining

Run the submitted evaluation retry, inspect scores, and iterate if SwD does not beat the full-scale baseline on compute while staying close on distribution and high-frequency metrics.

## Issues

The paper's original SDXL/SD3.5/FLUX/Wan experiments require large public diffusion models and many GPU-hours. This workspace uses a scaled tiny diffusion model to preserve the algorithmic procedure within budget.

The first submitted smoke job failed at startup due to Python path handling in the container. This was an entrypoint packaging bug, not an algorithm failure.

The second submitted smoke job completed method training but failed in the evaluator. The evaluator shape bug has been fixed. The first successful evaluation exposed an overly large unnormalized FFT feature scale, which has also been fixed.

## Deviations from Paper

The paper distills large latent text-to-image/video diffusion models using VAE latents, LoRA adapters, and teacher-generated prompt data. This reproduction substitutes a tiny convolutional diffusion teacher/student and procedural synthetic images so the SwD training and sampling algorithm can run under the available budget. The core procedure is preserved: teacher synthetic data, adjacent scale-pair training, clean `x0` upsampling before re-noising, progressive low-to-high sampling, and teacher-feature MMD. The submitted job uses the paper's MMD-only variant rather than the DMD/GAN extensions.
