# Research Direction

## Research Problem
This benchmark studies how to reduce few-step diffusion sampling cost by avoiding unnecessary full-resolution denoising at high noise levels while preserving final sample quality.

## Core Contribution
The relevant contribution area is progressive scale-wise diffusion distillation: how to train and sample one denoising generator across a low-to-high resolution schedule while preserving the target distribution.

## Approach Scope
Improvement attempts must remain within diffusion-style denoising and distillation. They may change scale schedules, timestep schedules, losses, feature matching, initialization, or scale-transition handling as long as generation still proceeds through noisy denoising states.

## Out of Bounds
- Replacing diffusion sampling with a GAN, autoregressive model, normalizing flow, or direct regression generator.
- Adding a separate super-resolution model that is not part of the reported denoising schedule.
- Optimizing only the evaluator features without preserving the denoising-distillation problem.
- Using external data or larger models to sidestep scale-wise distillation.
