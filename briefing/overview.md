# Overview

- **Paper ID:** 2503.16397
- **Title:** Scale-wise Distillation of Diffusion Models
- **Domain:** Generative Modeling / Diffusion Distillation
- **TL;DR:** SwD makes few-step diffusion sampling cheaper by raising the latent resolution over the sampling steps, and it distills the student with a patch-level MMD loss in teacher features.

## Short Summary

The paper argues that high-noise diffusion states do not need full spatial or temporal resolution, because noise masks their high frequencies. It proposes a single few-step generator that moves from low to high resolution. At each step it predicts a clean sample, upsamples it, and re-noises it at the next timestep. The student is trained on adjacent scale pairs. A patch-level MMD loss computed in the teacher's intermediate features distills well on its own or with DMD2/GAN losses. Large-scale results show about 2× faster image generation (about 3× for video) with similar or better automatic and human-evaluation quality.

## Key Results

- SDXL-SwD: 4-step 1024px generation at 0.11 s/image, with higher PickScore and HPSv3 than SDXL-DMD2 at 0.20 s/image.
- SD3.5-M and FLUX: scale-wise models match or beat full-resolution few-step models with the same number of steps, at about 2× lower latency (Tables 4, 7, 8). Patch FID shows no detail loss (Table 10).
- Wan2.1-SwD: 1.8 s/video versus 4.2 s/video for CausVid, with similar or better scores.

## This gym

This gym is a scaled-down, unconditional version: 32×32 procedural images, a frozen latent teacher and codec, and evaluator-run submissions at two compute budgets. See `HARDENING.md` for how the measurement was validated.
