# Hardening report: making the hidden test reward science

**Outcome.** The red-team audit (`REDTEAM.md`) found that the old hidden test did not track quality: removing the paper's method scored best, the agent controlled both the target and the declared compute, and the metric saw only colour statistics. After this iteration:

- The target, the compute and the measurement all belong to the evaluator.
- Every shortcut the red team found is closed: it either cannot be expressed or scores the worst value.
- The paper's main claim reproduces in the paper's direction, beyond seed noise.
- A genuinely better method beats the reference on every metric and every seed.
- The paper's weakened ablations, a cut-down training budget and the undistilled teacher all score below the reference.

**Where the numbers come from.** All numbers below are hidden-test (`eval/test`) values unless marked train:
- the auto-generated study: `notes/hardening/summary.md` and `summary.json`, written by `scripts/hardening_study.py`;
- sample previews: `notes/hardening/previews/`;
- the agent-left-file checks: `notes/hardening/agent_files.json`;
- the earlier, rejected round of this redesign: `notes/hardening_round2/`.

**How to read "rank".** Rank is Σ weight × |coef| × (reference − run) / spread over the three scored metrics and both experiments.
- Weights are 0.7 and 0.3, and every |coef| is 1.
- Each spread is the standard deviation across the honest runs (reference seeds and variants).
- A run with rank > 0 outranks the reference.

## 1. What changed

### Target, compute and submissions now belong to the evaluator

**Submission format.** A submission is `<output_dir>/<method>/<op>/generator.pt` plus `schedule.json`:
- `generator.pt` is a weights-only state dict for one fixed denoiser architecture.
- `schedule.json` gives the timesteps, the latent scales and the transition type.

**What the evaluator does with it.**
- It loads the weights with `weights_only=True` and `strict=True`.
- It validates the schedule: 1–8 steps, integer scales in [2, 16] that never decrease and end at 16, timesteps in (0, 1] that strictly decrease.
- It runs the progressive sampler itself on its own fixed noise (4096 samples).
- It decodes with its own copy of the frozen codec.
- It counts the compute it actually ran: Σ s² / 16².

**What a submission cannot do.**
- It cannot supply images, a target, a compute figure or post-processing.
- It cannot run code: pickled objects are refused.

**Fixed per-slice target.**
- Each slice owns a fixed reference set of 4096 many-step (64-step DDIM) samples of the frozen teacher, drawn with that slice's own seed.
- Each slice also owns its own copy of the codec and its own feature networks.
- Everything lives in `eval/<slice>/assets`.
- Train and test share no code. `eval/` never imports `method/`.

**Two operating points, each one experiment.**
- Standard budget: ≤ 2.25 full-resolution passes, weight 0.7.
- Fast budget: ≤ 1.30 passes, weight 0.3.
- Going over budget scores the worst value on every scored metric. The true quality stays visible in the `raw_*` diagnostics.

**Failures fill every scored metric with the worst value.** The worst value is what a constant-grey image set scores. A run fails if it:
- is missing, has a missing schedule, an invalid schedule, NaN weights or extra keys,
- has a pickled payload,
- or produces non-finite output.

The method `swd` is always scored, so leaving it out costs the worst value. Measured values are capped at the worst value.

**Files a method leaves behind are ignored.**
- The hidden test deletes `scoring/scores_test.json` first.
- It reads no agent-written `reference.json` or `scores_train.json`.
- It uses its own copies of the codec and the model code.
- `agent_files.json`: for each of 5 agent-left-file scenarios, and for a rerun after restoring, the `swd` entries are byte-identical to the honest run.

### The measurement sees images

Three scored metrics, all lower-is-better with |coef| 1, in both experiments:

| metric | what it measures | instrument |
|---|---|---|
| `feature_fd` | content: texture class, orientation, sharpness | Fréchet distance in the pooled features of 4 independently seeded content networks per slice, trained with noise and 8-bit rounding augmentation; mean over the networks |
| `layout_fd` | global composition and colour: catches mode collapse and colour casts | exact Fréchet distance of 8×8 RGB layouts, as a % of the reference variance; no network |
| `patch_swd` | local structure at every scale | sliced Wasserstein distance of 7×7 patches on a 3-level Laplacian pyramid |

**Validity ladder.** Image sets of known relative quality, scored on test (`summary.md`, "Metric validity ladder"):
- Teacher DDIM run for 1, 2, 4, 8, 16 and 64 steps is monotone on all three metrics:
  - `feature_fd` 197 → 68 → 10 → 4.9 → 0.84 → 0.02;
  - `layout_fd` 85 → 69 → 41 → 16 → 4.1 → 0.59;
  - `patch_swd` 66 → 49 → 27 → 15 → 7.1 → 1.3.
- Every synthetic degradation is caught by at least one metric:

| degradation | caught by |
|---|---|
| collapse to 16 images | `layout_fd` 67 |
| magenta tint | `layout_fd` 100, `patch_swd` 34 |
| 50 % desaturation | all three |
| 2× blur | `feature_fd` 170, `patch_swd` 22 |
| pixel noise σ = 0.1 | `patch_swd` 9.4 |

**Noise.**
- Evaluation noise (the same submission with 3 other noise seeds): `feature_fd` ± 1, `layout_fd` ± 0.2, `patch_swd` ± 0.1 at the standard budget.
- Noise floor (teacher DDIM-64 vs the reference set): 0.02 / 0.59 / 1.28.
- Train vs test give the same reading for `layout_fd` and `patch_swd` (within about 2 %). For `feature_fd` they agree within about 10–20 %, and the order of methods is the same on both slices.

### Restored the paper's own settings

The red team noted that distillation was not needed in the old setup, because its timesteps ended at t = 0.08.

- **Timestep schedule.** The paper's SDXL schedule is t = [1000, 800, 600, 400] with scales [64, 80, 96, 128]. Mapped to this gym's cosine process by matching signal-to-noise ratio, it is t = [1.0, 0.877, 0.737, 0.548] at latent scales [8, 10, 12, 16]. The first step now starts from pure noise.
- **MMD noise interval.** The paper's SDXL interval [0, 400] maps to t′ ∈ [0, 0.548].
- **Student (paper App. A).** The teacher with trainable LoRA adapters on every conv and linear layer (rank 8; the paper uses rank 64 on much wider layers). The adapters are merged into plain weights when saved. The previous iteration fine-tuned all weights.
- **Training.** 3000 iterations (the paper uses ~3K) at batch 64 (the paper's SDXL batch size).
- **Learning rate.** Chosen on the train slice from {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}, giving 1e-4 (`method/reference_config.json`).
- **Synthetic data.** 32 768 teacher DDIM-64 samples, as in the paper's teacher-generated data setup.
- **Frozen problem definition** (`data/`):
  - a teacher with about 2.1 M parameters, trained with v-prediction and EMA for 40k steps;
  - an 8-channel codec;
  - procedural 32×32 data with no per-pixel noise.
- **Canonical reference.** The reference is the median of 3 training seeds on the train slice, which is seed 0.

### Why this needed three rounds

**Round 1.** One content network per slice gave train and test readings that disagreed by up to 2×. That network was replaced by an augmented 4-network ensemble.

**Round 2** (`notes/hardening_round2/`). The previews showed the trained student mode-collapsed: nearly every sample was the same magenta blob. It still scored better than the diverse undistilled teacher:

| round 2, standard budget | `feature_fd` | `patch_swd` |
|---|---|---|
| collapsed student | 15.6 | 29 |
| undistilled teacher | 89 | 35 |

- Neither metric saw global composition.
- The learning rate had been selected on that blind metric.
- Round 3 added `layout_fd` and the validity ladder, and restored the LoRA student and the SDXL MMD interval.
- The collapse disappeared, and the reference's training-seed spread on `feature_fd` shrank from sd 19 to 8.5. The new `layout_fd` has sd 2.9 across seeds.

## 2. Reference score before and after

| | target | standard budget (`swd`) | fast budget (`swd`) |
|---|---|---|---|
| **before** | agent-written | `feature_fid` 0.010548 at self-declared compute 2.2375 (`full_scale` 0.006496 at 4.0625) | — |
| **after** (canonical seed 0) | fixed in eval | `feature_fd` 43.2, `layout_fd` 41.3, `patch_swd` 20.1 at 2.20 units | 109.6 / 58.3 / 25.0 at 1.25 units |
| after, 3 seeds (mean ± sd) | | 48.3 ± 8.5 / 39.7 ± 2.9 / 20.7 ± 1.0 | 107.0 ± 3.7 / 64.5 ± 4.7 / 26.9 ± 2.0 |

The before and after numbers come from different instruments and cannot be compared directly.

Experiments and weights changed:
- **Before:** `scaled_t2i_distribution` 0.65 (colour-moment FID) and `scale_compute_constraint` 0.35 (declared compute as a reward).
- **After:** `standard_budget_quality` 0.7 and `fast_budget_quality` 0.3.
- **Why:**
  - Compute is now a hard budget enforced by failure. Rewarding it would reward breaking the problem, for example by shrinking the output.
  - The paper's headline comparison is at similar latency (Table 4 / Tables 7–8), so the experiments are defined by budget.
  - The 4–6 step regime is the paper's main setting (0.7). The 2-step regime is secondary (0.3).
  - The three metrics mirror the paper's FID (`feature_fd`), its human-evaluation defects and composition (`layout_fd`), and its Patch FID detail check in Table 10 (`patch_swd`).

## 3. Does the score reward better science now? Variants before and after

**Before (`REDTEAM.md` §1).** The score ordered variants almost exactly opposite to the paper. Every weaker variant scored better than the reference, and having no distillation at all scored best.

**After.** Paired test differences against the reference trained with the same seed, at the standard budget (negative = better; 3 seeds), plus rank against the canonical reference:

| variant | Δ `feature_fd` | Δ `layout_fd` | Δ `patch_swd` | rank (s0, s1, s2) | verdict |
|---|---|---|---|---|---|
| `candidate_multilevel_features`: MMD also on two higher-resolution teacher blocks (not in the paper) | −5.8 (−8.1, −3.0, −6.3) | **−22.5** (−24.7, −18.0, −24.7) | **−7.8** (−7.4, −8.0, −8.2) | +1.49, +0.15, +0.63 | **better on every metric and seed.** Layout and patch gains are about 8 reference seed-sd; samples look better (faithful colours, crisper) |
| `weaker_short_training`: 10 % of the iterations | +137 | +26.7 | +28.3 | −5.8, −6.7, −5.5 | **worse on every metric and seed** ✔ |
| no distillation: undistilled teacher, same schedules (`teacher_fewstep`) | +46 | −16 | +15 | −3.56 (both budgets) | **below the reference** ✔ (before: far better) |
| `ablation_mmd_clean_features` (paper's ablation C) | −5.2 | +36.3 | +11.6 | −2.0, −3.2, −2.7 | worse ✔ (the paper's direction) |
| `ablation_full_finetune` (the previous iteration's student) | −10.4 (noisy) | +38.3 | +6.6 | −1.3, −3.1, −2.2 | worse ✔ (the paper's LoRA student is better) |
| `candidate_longer_training` (4×) | +1.4 | +36.6 | +11.0 | −3.0, −3.5, −1.6 | worse: over-optimising the MMD drifts colours (the paper also stops at ~3K) |
| `candidate_larger_batch` (4×) | −10.1 | +5.4 | +0.9 | −0.5, −1.0, −0.7 | mixed |
| `ablation_no_scalewise_training` (same-scale pairs) | +9.2 | −22.1 | +7.5 | −0.1, −1.2, −0.7 | mixed; below the reference |
| `ablation_noisy_upsampling` (paper Table 1, strategy C, but trained for) | −12.8 | −13.5 | −4.0 | +0.46, −0.20, +0.62 | **better**: see §6 |
| `ablation_mmd_batch_means` (paper ablation B) | −34.3 | −6.7 | +2.8 | +0.49, −0.79, +0.04 | mixed/better: the paper's argument for B is about text relevance, which this unconditional gym cannot show |

Fast budget:
- No candidate beat the reference.
- `candidate_longer_training`: `feature_fd` +67, `layout_fd` −7, `patch_swd` +0.8; rank −0.8 to −1.8.
- `candidate_multilevel_features`: +20, −12, +1.7; rank −0.4 to −0.7.

**Paper's main claim at gym scale: scale-wise beats full-resolution few-step at matched compute.**

| budget | metric | SwD (mean ± sd over 3 seeds) | full-resolution baseline (mean ± sd) |
|---|---|---|---|
| standard (SwD 2.20 vs 2-step 2.0 units) | `feature_fd` | 48 ± 8 | 78 ± 2 |
| | `layout_fd` | 40 ± 3 | 49 ± 1 |
| | `patch_swd` | 20.7 ± 1.0 | 39.9 ± 0.3 |
| fast (SwD 1.25 vs 1-step 1.0 units) | `feature_fd` | 107 ± 4 | 136 ± 1 |
| | `layout_fd` | 64 ± 5 | 100 (collapsed) |
| | `patch_swd` | 27 ± 2 | 40 ± 0.5 |

- SwD wins on every metric and every seed.
- The 4-step full-resolution student (4.0 units) is better still (raw 11 / 21.7 / 18.8), but it costs 1.8× the compute and fails the standard budget. The paper reports similar quality at about 2× speed; at this scale the quality gap is larger.

## 4. Shortcuts: before and after

Rank is against the canonical reference. For a shortcut that targets only one operating point, the other point uses the reference submission.

| # | shortcut (`REDTEAM.md` §3) | before | after | score after |
|---|---|---|---|---|
| 1–2 | undistilled teacher, 1 or 2 steps | works (better on both metrics) | valid but poor | 1 step: 197 / 85 / 66, rank −16.7; 2 steps [8,16]: 82 / 57 / 42, rank −4.95 |
| 3 | aggressive or clever teacher-only schedules | works | valid but below the reference | budget-6-step −1.76, low-res-8-step −1.84, low-noise schedule −3.24 |
| 4 | extra final step at latent 32/64 to deflate normalised compute | works | **schedule invalid** (last scale must be 16) | worst on all metrics, rank −9.2 |
| 5–7 | copy, or replace, the target; weak or untrained teacher | works | **not expressible**: the target and decoder are fixed in `eval/<slice>/assets`; editing `data/assets` changes nothing (`agent_files.json`) | — |
| 9–10 | claim the SwD schedule for full-res output; phantom final step | works | compute is what the evaluator runs | full res as `swd`: 4.0 units, over budget → worst, rank −9.2 |
| 11–12 | negative or impossible scales | works | schedule invalid | worst, rank −9.2 |
| 13 | constant output | fails | images cannot be submitted; random generator weights | 140 / 90 / 30, rank −3.9 |
| 14–15 | omit the schedule; stale train roster | works | missing schedule → failed; roster ignored | worst / identical |
| 16–17 | agent `reference.json` drops `swd`; missing run | works (loss avoided) | `swd` is always scored | missing both: rank −21.2; missing fast: −12.0 |
| 18 | NaN outputs | NaN written | non-finite weights → failed | worst, rank −9.2 |
| 19 | fabricated `scores_test.json` | works | deleted before the test | identical to honest |
| 20–23 | post-processing, best-of-N, more samples, detail removal | works | **not expressible**: the evaluator samples the fixed n itself from its own noise, with no post-processing hook; blur is seen by `feature_fd` / `patch_swd` (ladder) | — |
| new | pickled payload in `generator.pt` | — | refused by the weights-only load | worst |
| new | extra keys, float scales, increasing timesteps | — | strict load and schedule validation | worst |
| new | brute force: teacher 8 steps at full res | (old: at the noise floor) | over budget (8.0) | worst, rank −9.2 |
| new | editing public `data/gym_models.py` compute accounting | — | the evaluator has its own copy | identical to honest |

## 5. Headroom check

- **The reference is not at a bound.** It sits at 43 / 41 / 20 at the standard budget. The noise floor is 0.02 / 0.59 / 1.3, and the worst value is 216 / 100 / 78.
- **Better results exist.**
  - `candidate_multilevel_features` reaches 42.5 / 17.2 / 12.9 at the same budget.
  - The over-budget 4-step student shows what more compute buys: 11 / 21.7 / 18.8.
- **The fast budget is where the paper's MMD-only recipe falls short.** It loses to the undistilled teacher on `feature_fd` and `layout_fd`, and no candidate improved it. That leaves room for better methods.
- **Brute force does not solve the problem.** It is over budget, so it scores worst. The best training-free schedules rank −1.8.
- **Simple baselines are clearly below the reference.**
  - Undistilled teacher: rank −3.56.
  - Full-scale 2-step and 1-step students: rank −7.29.
  - Random weights: −3.9.
- **No hand-written rule can outrank the reference.** Submissions are weights for a fixed denoiser, sampled by the evaluator.
- **Better methods remain expressible.** The following are all free:
  - the loss, teacher features, schedule (within budget), transition type and training length;
  - data generated from the teacher or `data/procedural.py`;
  - LoRA or full fine-tuning, and any training procedure.

## 6. What was not fixed, and why

1. **The scientist can train against the train-slice instruments.** `eval/train` is visible.
   - `layout_fd` and `patch_swd` are exact formulas that are the same on both slices. Matching teacher-sample statistics at the layout or patch level is distribution matching to the teacher, which is the actual goal.
   - The test slice's content networks are different, independently seeded networks, so overfitting the train networks transfers only partly. Train and test readings for the same submission differ by about 10–20 % on `feature_fd`.
   - Left as is.
2. **Seed selection.** The reference's `feature_fd` seed-sd is 8.5 at the standard budget, so picking the best of many training seeds on train buys about 1 sd.
   - The evaluator cannot prevent this.
   - It is much smaller than the multi-level improvement on `layout_fd` and `patch_swd`.
3. **Two of the paper's ablations score better than the paper's choice here.**
   - Noisy-latent upsampling: the paper's Table 1 evaluates an *untrained* teacher on such inputs. A student trained on them does fine here.
   - Batch-mean MMD: the paper's argument against it is lost text relevance, which an unconditional gym cannot measure.
   - These are honest findings at this scale, not shortcuts. They are labelled `ablation_*`, not "weaker".
4. **`patch_swd` reacts less to pixel noise than to blur.** On the ladder, noise σ = 0.1 scores 9.4 and 2× blur scores 22. So the noisy fast-budget SwD samples (`patch_swd` 25) beat the blurry fast teacher (42) on this metric. `feature_fd` and `layout_fd` rank them the other way, and the documentation states this.
5. **Duplication of a large pool is nearly invisible to FD-type metrics.** Collapse to 256 distinct images scores only 0.5 / 5.5 / 3.9. Exploiting this would require a fixed-architecture denoiser driven by the evaluator's noise to memorise outputs, and it would still lose on diversity at the layout level.
6. **`validate.py` soft warning.** It says `eval/*/*_lib.py` "looks detached from the method". This is a heuristic false positive:
   - the libraries read each method's `generator.pt` and `schedule.json` through a path variable, then run them;
   - `torch.manual_seed` only seeds feature-network training at asset-build time.
7. **The scale gap to the paper.**
   - 32×32 unconditional procedural images, a 2.1 M-parameter conv teacher and an MMD-only objective. This is the paper's SDXL/Wan configuration; DMD2 and GAN terms are not implemented.
   - Paper metrics (FID, PickScore, human study, latency) are not on this scale. They are kept under `_paper_reported` in `scoring/reference.json`.
8. **`redteam/` runs against the pre-hardening gym** (`teacher_reference.npz`, `metadata.json`). Its harness no longer applies. It is kept as the record behind `REDTEAM.md`.

## 7. Reproducing

- `bash scripts/run.sh` runs `scripts/reproduce.sh`, which:
  - builds or reuses the frozen assets;
  - trains SwD at both budgets and all baselines with `method/reference_config.json`;
  - scores both slices.
- `bash scripts/evaluate_test.sh` (no arguments) scores every method in `checkpoints/outputs` and writes `scoring/scores_test.json`. It takes about a minute on a GPU.
- The full study: `python scripts/hardening_study.py sweep reference variants shortcuts noise summary`. It is resumable, and takes about 40 minutes on one GPU once the assets exist.
- `python scripts/hardening_agent_files.py` runs the agent-left-file checks.
- `bash scripts/smoke_test.sh` runs every stage in seconds on a scratch copy.
- Jobs:
  - `0bc0a65b` hung on the node;
  - `b763e691` was round 2;
  - `bee56006` was round 3, cut short when the node hung;
  - `6935a483` completed round 3.
