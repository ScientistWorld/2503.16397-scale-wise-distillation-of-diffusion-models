# Problem Definition

## Research Question

A pretrained diffusion model (the teacher) produces good samples only with many denoising steps. Can it be turned into a generator that produces samples just as good, from the teacher's own distribution, with only a few denoising passes worth of compute?

## Why It Matters

Sampling cost dominates the deployment of image and video diffusion models. Every denoising pass at full resolution is expensive. A generator that keeps the teacher's content, composition and fine detail at a small, fixed compute budget makes generation several times cheaper.

## Setting

The benchmark is a scaled-down, unconditional version of the problem:
- **Images:** 32×32 procedural images (coloured blobs on oriented stripe and checker textures).
- **Codec:** a frozen codec maps images to a 16×16, 8-channel latent space.
- **Teacher:** a frozen diffusion teacher is defined in that latent space. Both the teacher and the codec are in `data/assets/`.
- **Target:** the teacher's own many-step samples.
- **Generator:** a fixed denoiser architecture. A sampling schedule gives the noise levels, and the latent resolution used at each step.
- **Compute:** the cost of a step grows with the square of its latent resolution. One pass at the full 16×16 latent costs 1 unit.

## Success Criteria

At each of two budgets, the generator's samples should be as close as possible to the teacher's many-step distribution in:
- content;
- global composition and colour diversity;
- local detail.

| budget | limit |
|---|---|
| standard | ≤ 2.25 units |
| fast | ≤ 1.30 units |

Going over budget, or producing an invalid submission, counts as failure.
