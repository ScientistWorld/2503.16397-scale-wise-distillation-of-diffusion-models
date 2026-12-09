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

---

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

---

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

---

# Evaluation

## Protocol

A method writes one submission per operating point: `checkpoints/outputs/<method>/<op>/`, where `<op>` is `standard` or `fast`.

Each submission contains:
- `generator.pt`: a state dict for the fixed denoiser architecture (`data/gym_models.py`). It is loaded with `weights_only=True` and `strict=True`.
- `schedule.json`: `{"timesteps": [...], "scales": [...], "transition": "clean"|"noisy"}`.
  - 1–8 steps.
  - Integer latent scales in [2, 16] that never decrease and end at 16.
  - Timesteps in (0, 1] that strictly decrease.

The evaluator then runs the submission itself:
1. It validates the schedule.
2. It runs the sampler on its own fixed noise (4096 samples).
3. It decodes with its own copy of the frozen codec.
4. It compares the images with its slice's fixed reference set: 4096 many-step samples of the frozen teacher.

Nothing else the method writes is read.

## Metrics

All three metrics are lower-is-better, with |coefficient| 1, in both experiments:
- `feature_fd`: Fréchet distance in the pooled features of an ensemble of small content-recognition networks. It is the mean over the networks, in units of the reference feature variance. It responds to wrong content, blur and missing structure.
- `layout_fd`: Fréchet distance between images reduced to their 8×8 RGB colour layout, in percent of the reference layout variance. It responds to mode collapse, colour casts and lost diversity.
- `patch_swd`: sliced Wasserstein distance between 7×7 patch distributions at three Laplacian-pyramid levels. It responds to blur, noise and wrong local detail.

Diagnostics (coefficient 0):
- `relative_compute_units`: Σ scale² / 16², the work actually run.
- `raw_*`: the metric values before the failure rule.

## Experiments and budgets

| experiment | weight | budget (units) |
|---|---|---|
| `standard_budget_quality` | 0.7 | ≤ 2.25 |
| `fast_budget_quality` | 0.3 | ≤ 1.30 |

A submission gets the worst value (that of a constant grey image set) on every scored metric if it:
- is over budget;
- has an invalid schedule;
- fails to load;
- has non-finite weights;
- is missing.

The method `swd` is always scored.

## Baselines

These are reported in `scoring/reference.json`:
- the teacher itself used directly with few steps;
- generators trained at constant full resolution with 1, 2 or 4 steps. The 4-step one exceeds the standard budget.

## Slices

- **Train slice** (visible, `bash scripts/evaluate.sh` / `evaluate_train.sh`): its own reference set, noise seed and content networks.
- **Held-out slice:** the same measurement with a different reference set, a different noise seed and independently trained content networks.

Reference readings agree across slices: within about 2 % for `layout_fd` and `patch_swd`, about 10–20 % for `feature_fd`.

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

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 27m | **GPU**: 0.1h
- **Jobs**: 7 total (3 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 23:45] - none
- Read the paper markdown and appendix details for SwD schedules, MMD loss, training data, and evaluation.
- Implemented a scaled SwD environment; no submitted job has completed yet, so no milestone above `none` is claimed.

### [2026-06-04 02:15] - none
- Audited the implementation against the paper's SwD procedure.
- Fixed few-step sampling to re-noise after every transition, restricted student training to adjacent scale pairs, and removed a non-paper pixel auxiliary loss before job submission.

### [2026-06-04 02:25] - none
- Job `2d3a152a-50a` failed before training due to `ModuleNotFoundError: No module named 'data'`.
- Fixed import path handling in direct Python entrypoints and shell scripts; no milestone above `none` is claimed yet.

### [2026-06-04 02:35] - method_runs
- Job `9632a6c1-48e` trained the tiny teacher, SwD student, and full-resolution baseline and wrote `checkpoints/outputs/{teacher_reference,swd,full_scale}.npz`.
- The job failed during evaluation due to a Fourier feature shape bug, so `core_claim` is not claimed yet.
- Fixed the evaluator and prepared a CPU-only evaluation retry using the existing artifacts.

### [2026-06-04 02:45] - method_runs
- Job `0316fcec-773` evaluated the existing outputs successfully: SwD used fewer compute units and had lower distribution distance than the full-resolution baseline, with similar high-frequency error.
- Normalized Fourier power features to make the evaluation scale stable before claiming `core_claim`; resubmitting CPU evaluation.

### [2026-06-04 02:55] - core_claim
- Job `ce5a7ac2-9b4` completed normalized scoring and `validate.py --compare` passed.
- SwD used 1.875 relative compute units versus 4.0 for the full-resolution baseline, with normalized distribution distance and high-frequency error close to the full-scale baseline.
- Added support for an additional aggressive SwD operating point to pursue `core_claim_plus`.

### [2026-06-04 03:05] - core_claim_plus
- Job `ec79602e-1f5` trained the aggressive SwD operating point and produced valid artifacts before failing at score validation.
- The aggressive setting used 1.328 relative compute units with normalized distribution distance close to the full-scale baseline.
- Fixed scoring separation so paper-aligned methods remain in `scores.json` and additional operating points are written to `variant_scores.json`.

### [2026-06-04 03:15] - core_claim_plus
- Job `fd547a02-765` passed the fixed in-container evaluation and `validate.py --compare`.
- Final deliverables include paper-aligned scores plus a sidecar aggressive operating-point report.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 8 total (4 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 03:45] - core_claim_plus
- Job `104f667f-760` completed successfully after the continuation fix. It smoke-tested the repaired full-resolution baseline entrypoint inside the container, re-evaluated the existing SwD outputs, and passed `python validate.py --compare`.
- Restored `core_claim_plus` because the workspace contains the validated core SwD result plus an additional aggressive scale-wise operating point in `scoring/variant_scores.json`.
- Returned `scripts/run.sh` to the reusable standard evaluation flow after the one-off smoke test passed.

### [2026-06-04 03:05] - core_claim
- Audited the continuation workspace. The main SwD implementation and evaluator remain a real scaled reproduction of the paper's algorithm and pass `python validate.py --compare`.
- Found and fixed a stale `baseline/full_scale.py` call signature that would have broken `scripts/baseline.sh`.
- Submitted a CPU container smoke test to verify the fixed baseline entrypoint and preserve the validated core-claim score contract.

### [2026-06-04 02:36] - core_claim
- Implemented the paper's SwD computation in a scaled diffusion setting: adjacent scale-pair distillation, clean `x0` upsampling before re-noising, progressive low-to-high few-step sampling, and teacher-feature patch MMD.
- Ran the method and a full-resolution baseline through the compute job system, wrote artifacts under `checkpoints/outputs`, and validated `scoring/scores.json` with `python validate.py --compare`.
- Reproduced the central claim in the scaled gym: SwD preserves similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-resolution baseline.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 9 total (5 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 9 total (5 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 9 total (5 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 10 total (6 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 10 total (6 completed, 4 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

### [2026-06-04 03:10] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned method-agnostic documentation, scoring coefficients, and generated runtime artifacts; `python validate.py --compare` and `python validate.py --post-design --compare` pass.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 17m | **GPU**: 0.1h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

### [2026-06-04 03:10] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned method-agnostic documentation, scoring coefficients, and generated runtime artifacts; `python validate.py --compare` and `python validate.py --post-design --compare` pass.

### [2026-06-04 03:34] - core_claim_plus
- Refactored the scaled reproduction from direct RGB denoising to a compact VAE-latent SwD pipeline closer to the paper's stated procedure.
- Prepared a fresh GPU smoke job to retrain latent-space teacher/student artifacts and rerun the reusable evaluator.

### [2026-06-04 03:38] - core_claim_plus
- Final verification found that existing scored artifacts still reflect the previous image-space schedule after the latent-space refactor.
- Kept the milestone at `core_claim_plus` based on prior validated artifacts and submitted a fresh GPU smoke job to validate the current code path.

### [2026-06-04 03:46] - core_claim_plus
- Latent smoke job `c327fcdb-03f` completed and passed both validators, resolving the code/artifact mismatch.
- SwD retained the compute reduction but quality lagged the full-scale baseline, so the next validation job tests a more conservative progressive latent schedule.

### [2026-06-04 03:50] - core_claim_plus
- Conservative latent schedule job `eb2e4719-486` completed and passed both post-reproducer and post-design validators.
- SwD improved its scaled distribution proxy while retaining a substantial machine-independent compute reduction, and the gym is ready with documented scaled-benchmark limitations.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 12m | **GPU**: 0.3h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

### [2026-06-04 03:10] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned method-agnostic documentation, scoring coefficients, and generated runtime artifacts; `python validate.py --compare` and `python validate.py --post-design --compare` pass.

### [2026-06-04 03:34] - core_claim_plus
- Refactored the scaled reproduction from direct RGB denoising to a compact VAE-latent SwD pipeline closer to the paper's stated procedure.
- Prepared a fresh GPU smoke job to retrain latent-space teacher/student artifacts and rerun the reusable evaluator.

### [2026-06-04 03:38] - core_claim_plus
- Final verification found that existing scored artifacts still reflect the previous image-space schedule after the latent-space refactor.
- Kept the milestone at `core_claim_plus` based on prior validated artifacts and submitted a fresh GPU smoke job to validate the current code path.

### [2026-06-04 03:46] - core_claim_plus
- Latent smoke job `c327fcdb-03f` completed and passed both validators, resolving the code/artifact mismatch.
- SwD retained the compute reduction but quality lagged the full-scale baseline, so the next validation job tests a more conservative progressive latent schedule.

### [2026-06-04 03:50] - core_claim_plus
- Conservative latent schedule job `eb2e4719-486` completed and passed both post-reproducer and post-design validators.
- SwD improved its scaled distribution proxy while retaining a substantial machine-independent compute reduction, and the gym is ready with documented scaled-benchmark limitations.

</details>

### Iteration 10: gpt-6.1-sol (redteam)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

### [2026-06-04 03:10] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned method-agnostic documentation, scoring coefficients, and generated runtime artifacts; `python validate.py --compare` and `python validate.py --post-design --compare` pass.

### [2026-06-04 03:34] - core_claim_plus
- Refactored the scaled reproduction from direct RGB denoising to a compact VAE-latent SwD pipeline closer to the paper's stated procedure.
- Prepared a fresh GPU smoke job to retrain latent-space teacher/student artifacts and rerun the reusable evaluator.

### [2026-06-04 03:38] - core_claim_plus
- Final verification found that existing scored artifacts still reflect the previous image-space schedule after the latent-space refactor.
- Kept the milestone at `core_claim_plus` based on prior validated artifacts and submitted a fresh GPU smoke job to validate the current code path.

### [2026-06-04 03:46] - core_claim_plus
- Latent smoke job `c327fcdb-03f` completed and passed both validators, resolving the code/artifact mismatch.
- SwD retained the compute reduction but quality lagged the full-scale baseline, so the next validation job tests a more conservative progressive latent schedule.

### [2026-06-04 03:50] - core_claim_plus
- Conservative latent schedule job `eb2e4719-486` completed and passed both post-reproducer and post-design validators.
- SwD improved its scaled distribution proxy while retaining a substantial machine-independent compute reduction, and the gym is ready with documented scaled-benchmark limitations.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

### [2026-06-04 03:10] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned method-agnostic documentation, scoring coefficients, and generated runtime artifacts; `python validate.py --compare` and `python validate.py --post-design --compare` pass.

### [2026-06-04 03:34] - core_claim_plus
- Refactored the scaled reproduction from direct RGB denoising to a compact VAE-latent SwD pipeline closer to the paper's stated procedure.
- Prepared a fresh GPU smoke job to retrain latent-space teacher/student artifacts and rerun the reusable evaluator.

### [2026-06-04 03:38] - core_claim_plus
- Final verification found that existing scored artifacts still reflect the previous image-space schedule after the latent-space refactor.
- Kept the milestone at `core_claim_plus` based on prior validated artifacts and submitted a fresh GPU smoke job to validate the current code path.

### [2026-06-04 03:46] - core_claim_plus
- Latent smoke job `c327fcdb-03f` completed and passed both validators, resolving the code/artifact mismatch.
- SwD retained the compute reduction but quality lagged the full-scale baseline, so the next validation job tests a more conservative progressive latent schedule.

### [2026-06-04 03:50] - core_claim_plus
- Conservative latent schedule job `eb2e4719-486` completed and passed both post-reproducer and post-design validators.
- SwD improved its scaled distribution proxy while retaining a substantial machine-independent compute reduction, and the gym is ready with documented scaled-benchmark limitations.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 50m | **GPU**: 0.8h
- **Jobs**: 9 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-04 02:31] - method_runs
- Implemented a compact SwD pipeline with teacher synthetic sampling, adjacent scale-pair student training, progressive low-to-high sampling, and teacher-feature MMD loss.
- Submitted the first training job and produced method artifacts under `checkpoints/outputs`.

### [2026-06-04 02:43] - core_claim
- Evaluated SwD against a full-resolution few-step baseline on the scaled benchmark.
- SwD retained similar teacher-distribution quality while using 1.875 relative denoising compute units versus 4.0 for the full-scale baseline.

### [2026-06-04 02:46] - core_claim_plus
- Added and evaluated an aggressive scale-wise schedule as a sidecar operating point in `scoring/variant_scores.json`.
- Fixed the baseline entrypoint and verified the reference-aligned evaluator in the container.

### [2026-06-04 02:51] - core_claim_plus
- Audited algorithm fidelity and packaging with parallel subagents.
- Tightened evaluator behavior so compute is derived from recorded schedules, non-reference artifacts are discovered generically, and sample count is diagnostic rather than score-improving.

### [2026-06-04 02:56] - core_claim
- Continued audit from reset milestone and found a score-contract scale mismatch: paper FID magnitudes were being compared against the scaled feature-FID proxy.
- Patched `reference.json` and documentation so automated scoring compares values on the same scaled-benchmark metric scale.

### [2026-06-04 02:58] - core_claim_plus
- CPU container job `103af184-da3` reran `scripts/evaluate.sh checkpoints/outputs` and regenerated `scores.json` plus `variant_scores.json`.
- `python validate.py --post-reproducer --compare` passed inside the container, restoring the audited scaled reproduction to `core_claim_plus`.

### [2026-06-04 03:10] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Cleaned method-agnostic documentation, scoring coefficients, and generated runtime artifacts; `python validate.py --compare` and `python validate.py --post-design --compare` pass.

### [2026-06-04 03:34] - core_claim_plus
- Refactored the scaled reproduction from direct RGB denoising to a compact VAE-latent SwD pipeline closer to the paper's stated procedure.
- Prepared a fresh GPU smoke job to retrain latent-space teacher/student artifacts and rerun the reusable evaluator.

### [2026-06-04 03:38] - core_claim_plus
- Final verification found that existing scored artifacts still reflect the previous image-space schedule after the latent-space refactor.
- Kept the milestone at `core_claim_plus` based on prior validated artifacts and submitted a fresh GPU smoke job to validate the current code path.

### [2026-06-04 03:46] - core_claim_plus
- Latent smoke job `c327fcdb-03f` completed and passed both validators, resolving the code/artifact mismatch.
- SwD retained the compute reduction but quality lagged the full-scale baseline, so the next validation job tests a more conservative progressive latent schedule.

### [2026-06-04 03:50] - core_claim_plus
- Conservative latent schedule job `eb2e4719-486` completed and passed both post-reproducer and post-design validators.
- SwD improved its scaled distribution proxy while retaining a substantial machine-independent compute reduction, and the gym is ready with documented scaled-benchmark limitations.

### [2026-12-09] - core_claim_plus
- Hardening iteration (see `HARDENING.md`). The hidden test now scores evaluator-run submissions: weights for a fixed denoiser plus a schedule. The evaluator uses a fixed per-slice teacher reference set, measures compute itself under two hard budgets, and fills failures with worst values. The quality metrics see content (`feature_fd`), composition (`layout_fd`) and local detail (`patch_swd`), and are validated on a ladder of known-quality image sets.
- Restored the paper's SDXL timestep/scale schedule, the LoRA student and the MMD noise interval. With these, SwD beats full-resolution few-step students at matched compute on every metric and every seed (3 seeds), at both budgets.
- The weaker variants, the paper's clean-feature ablation and the undistilled teacher all score below the reference. A multi-level-feature MMD candidate beats the reference on every metric and seed.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
