# Experiment Overview

## standard_budget_quality

Tests whether a few-step generator can reproduce the teacher's sample distribution while spending at most about two full-resolution denoising passes. Quality is judged on three complementary aspects:
- **content** (`feature_fd`);
- **global composition and colour diversity** (`layout_fd`);
- **local detail at several scales** (`patch_swd`).

Exceeding the budget, or submitting something invalid, scores the worst value on all of them.

## fast_budget_quality

The same question under a much tighter budget: about one full-resolution pass plus a little extra work. This is where few-step generators degrade most. The reference result leaves clear room for improvement here.
