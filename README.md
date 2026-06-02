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

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Can a few-step generative model reduce the computation spent at intermediate denoising stages while preserving the quality and high-frequency detail of the final generated samples?

## Why It Matters

High-resolution image and video generation is dominated by repeated denoising at large spatial or temporal resolutions. A good solution would make sampling cheaper without simply lowering output resolution or visibly degrading sample quality.

## Success Criteria

A successful system should match a teacher or full-resolution few-step baseline on distributional quality, retain high-frequency detail, and use fewer machine-independent denoising compute units per sample.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces Scale-wise Distillation (SwD), a framework that distills a diffusion generator into a few-step model whose intermediate samples grow from low to high resolution during sampling. It also introduces a patch-level Maximum Mean Discrepancy loss in pretrained diffusion-model feature space.

## Approach

SwD assigns every few-step denoising timestep a non-decreasing latent scale. Sampling starts from low-resolution noise; each step predicts a clean sample, upsamples that clean prediction, and then re-noises it for the next timestep. Training samples adjacent scale pairs, downscales teacher-generated data in pixel space, encodes target-scale data, noises an upsampled lower-scale sample, and trains the student to predict the target clean sample. The MMD loss noises fake and real samples, extracts intermediate teacher features, averages spatial tokens per image, and minimizes the squared distance between fake and real feature means.

## Main Claims

The primary claim is that progressive scale-wise few-step sampling provides large compute savings over full-resolution few-step sampling without sacrificing generation quality. Secondary claims are that clean-prediction upsampling before re-noising is the correct scale-transition strategy, and that the proposed patch-level MMD loss is an effective standalone or auxiliary distillation objective.

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The full paper reports text-to-image preference/reward metrics, FID, GenEval, video rewards, VBench, latency, and patch-level detail metrics. This scaled gym evaluates the same scientific goals with local, method-agnostic metrics: a feature-moment FID proxy against teacher samples (lower is better), algorithmic denoising compute units from the scale schedule (lower is better), and high-frequency spectral error against teacher samples (lower is better).

## Baselines and Targets

The reusable baseline is a constant full-resolution few-step student. The target method should approach or improve its distribution score and high-frequency score while using substantially fewer denoising compute units.

## Evaluation Protocol

Methods write generated artifacts under `checkpoints/outputs`: `teacher_reference.npz`, `swd.npz`, and `full_scale.npz`, each containing NCHW images in `[-1, 1]`; method files also include a `compute_units` scalar. Run `bash scripts/evaluate.sh checkpoints/outputs` to compute `scoring/scores.json`. Evaluation code must not import from `method/`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 1 total (0 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:45] - none
- Read the paper markdown and appendix details for SwD schedules, MMD loss, training data, and evaluation.
- Implemented a scaled SwD environment; no submitted job has completed yet, so no milestone above `none` is claimed.

</details>


---

# Reproduction Milestones

**Current: none**

## Stop Justification
- Completed at milestone `none`.
