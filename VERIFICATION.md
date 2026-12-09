# Verification Report (hardening iteration)

## What was checked

All of this was checked in GPU job `6935a483-fd9`, which followed jobs `b763e691` and `bee56006`.
- **Smoke test** of every stage.
- **Train-slice hyperparameter selection.**
- **3 reference seeds.**
- **12 variants** (×3 seeds).
- **17 shortcut submissions.**
- **Evaluation-noise and noise-floor measurements.**
- **A metric-validity ladder.**
- **The real `scripts/evaluate_test.sh`**, run with 5 agent-left-file scenarios. Each left the `swd` entries identical to the honest run.

`python validate.py` and `python validate.py --post-design --compare` pass.

`validate.py` raises one soft warning: the eval libraries "look detached". This is a heuristic false positive. They load each method's `generator.pt` through a path variable, and `torch.manual_seed` only seeds asset-build training.

## Judgment

- Milestone: core_claim_plus.
- The paper's main claim reproduces in the paper's direction beyond seed noise: scale-wise beats full-resolution few-step students at matched compute, at both budgets.
- The secondary claims are mixed at this scale:
  - The paper's clean-feature MMD ablation is worse, as the paper reports.
  - Its noisy-upsampling and batch-mean ablations are not worse.
- Ready for gym use: yes. See `HARDENING.md`, §5 (headroom) and §6 (limitations).
