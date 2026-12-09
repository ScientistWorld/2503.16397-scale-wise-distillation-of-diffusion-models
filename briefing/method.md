# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces Scale-wise Distillation (SwD). It distills a diffusion model into a few-step generator whose intermediate samples grow from low to high resolution during sampling, so the early, high-noise steps are cheap. It also introduces a patch-level Maximum Mean Discrepancy (MMD) loss computed in the teacher's own feature space. The paper's SDXL and Wan2.1 models are distilled with this loss alone.

## Approach

**Scale schedule.** Each few-step timestep t_i is paired with a latent scale s_i from a schedule that never decreases.

**Sampling.**
1. Start from noise at the lowest scale.
2. Each step predicts a clean latent.
3. Upsample that prediction bicubically to the next scale.
4. Re-noise it to the next timestep.

The paper's Table 1 shows that upsampling the clean prediction keeps the noise statistics correct, unlike upsampling the noisy latent.

**Training** (the student starts as the teacher plus LoRA adapters):
1. Sample a pair of adjacent scales.
2. Downscale the teacher-generated training images in pixel space to both scales, then encode them.
3. Upsample the lower-scale latent to the higher scale and noise it to that step's timestep.
4. The student predicts the clean latent at the higher scale.

**MMD loss** (Eq. 2):
1. Noise the prediction and the target to a shared t′ in a low-to-mid interval ([0, 400] for SDXL).
2. Extract the teacher's middle-block feature maps.
3. Average the spatial tokens per image.
4. Minimise the squared distance between the per-image means.

## Main Claims

1. Scale-wise few-step generation reaches quality similar to, or better than, full-resolution few-step generation at about 2× lower latency (Tables 4, 7, 8, 10). At matched latency (scale-wise 4–6 steps vs full-scale 2 steps) it is clearly better.
2. Upsampling the clean prediction before re-noising is the right transition (Table 1).
3. Patch MMD in teacher features is an effective distillation objective, alone or with DMD2/GAN. Its per-image means and noised features both matter (Table 6).

## In this gym

The reference implementation is `method/swd.py`:
- The paper's SDXL schedule t = [1000, 800, 600, 400], s = [64, 80, 96, 128] is mapped by signal-to-noise ratio to t = [1.0, 0.877, 0.737, 0.548], s = [8, 10, 12, 16].
- The fast budget uses s = [8, 16].
- Objective: MMD only.
- LoRA rank 8.
- 3000 iterations at batch 64, learning rate 1e-4 (selected on the train slice).
