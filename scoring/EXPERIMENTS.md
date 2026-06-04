# Experiment Overview

## scaled_t2i_distribution
Tests whether the reproduced generator produces samples whose aggregate visual statistics are close to the teacher-generated reference distribution under the benchmark's standard sample format.

## scale_compute_constraint
Tests whether the reproduced generator uses fewer machine-independent denoising compute units per sample than a constant full-resolution few-step baseline.

Additional result variants are any method artifacts beyond the paper-reference names in `scoring/reference.json`. They are discovered automatically from `.npz` files and written to `scoring/variant_scores.json` because `scoring/scores.json` is reserved for methods that have paper-derived entries in `reference.json`.
