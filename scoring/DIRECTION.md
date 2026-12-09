# Research Direction

## Research Problem

How do you turn a slow, many-step diffusion model into a few-step generator that works within a fixed sampling-compute budget? It must still reproduce the teacher's sample distribution: content, composition and fine detail.

## Core Contribution

The relevant area is **few-step distillation of diffusion models under a compute budget**:
- how the few denoising steps are scheduled, in noise level and in spatial resolution;
- how the transitions between steps are handled;
- which training objective makes a few-step student match the teacher's distribution.

## Approach Scope

Improvements must stay within diffusion-style sampling with the benchmark's fixed denoiser. Every change below is in scope:
- the training objective and the teacher signals it uses;
- the training procedure (initialisation, adapters or full fine-tuning, data generated from the teacher, curriculum, duration);
- the timestep and scale schedule within the budget;
- the transition type.

## Out of Bounds

- Replacing the fixed denoiser, or adding modules, post-processing or a separate upscaler. The evaluator rejects these.
- Using external data or pretrained models other than the frozen teacher and codec.
- Editing `eval/`, `data/assets/`, or the public sampler and compute accounting.
- Tuning against the visible evaluation instruments in place of the distribution-matching problem.
  - The held-out slice uses a different reference set, a different noise seed and different content networks.
