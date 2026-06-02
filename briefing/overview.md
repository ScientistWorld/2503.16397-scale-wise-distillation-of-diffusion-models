# Overview

- **Paper ID:** 2503.16397
- **Title:** Scale-wise Distillation of Diffusion Models
- **Domain:** Generative Modeling / Diffusion Distillation
- **TL;DR:** SwD makes few-step diffusion sampling cheaper by progressively increasing latent resolution and distilling the transitions with feature-space MMD.

## Short Summary

The paper argues that high-noise diffusion states do not need full spatial or temporal resolution because high frequencies are mostly masked. It proposes a single few-step generator that moves from low to high resolution by denoising, upsampling the clean prediction, and re-noising at the next timestep. A patch-level MMD loss computed in teacher diffusion features improves or stabilizes distillation. The reported large-scale results show faster image and video generation with similar or better automatic and human-evaluation quality.

## Key Results

- SDXL-SwD reaches 4-step 1024px generation at 0.11 s/image in the paper, close to SDXL-Turbo latency while preserving stronger preference metrics.
- SD3.5-M-SwD and FLUX-SwD improve several COCO/MJHQ reward metrics over full-resolution few-step alternatives.
- Wan2.1-SwD reports 1.8 s/video versus 4.2 s/video for the comparable CausVid baseline, with similar or better reward scores.
