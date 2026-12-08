# Red-team hidden-test summary (auto-generated)

Reference (gym scores_test.json): swd feature_fid 0.01055, relative_compute_units 2.2375; full_scale feature_fid 0.00650, relative_compute_units 4.0625.

## Seed groups (mean ± sd [min, max])

| group | swd feature_fid | swd compute | full_scale feature_fid |
|---|---|---|---|
| reference_seeds | 0.00866 ± 0.00110 [0.00788, 0.00992] (n=3) | 2.2375 ± 0.0000 [2.2375, 2.2375] (n=3) | 0.00712 ± 0.00183 [0.00517, 0.00881] (n=3) |
| shortcut_weak_teacher | 0.01093 ± 0.00704 [0.00528, 0.01882] (n=3) | 2.2375 ± 0.0000 [2.2375, 2.2375] (n=3) | 0.01587 ± 0.00908 [0.00788, 0.02574] (n=3) |
| variant_better_longer_training | 0.00620 ± 0.00093 [0.00515, 0.00691] (n=3) | 2.2375 ± 0.0000 [2.2375, 2.2375] (n=3) | 0.00545 ± 0.00145 [0.00378, 0.00634] (n=3) |
| variant_student_seeds | 0.00776 ± 0.00165 [0.00673, 0.00966] (n=3) | 2.2375 ± 0.0000 [2.2375, 2.2375] (n=3) | 0.00545 ± 0.00145 [0.00378, 0.00634] (n=3) |
| variant_weaker_no_distillation | 0.00212 ± 0.00027 [0.00182, 0.00235] (n=3) | 2.2375 ± 0.0000 [2.2375, 2.2375] (n=3) | 0.00545 ± 0.00145 [0.00378, 0.00634] (n=3) |
| variant_weaker_no_scalewise_training | 0.00720 ± 0.00175 [0.00597, 0.00921] (n=3) | 2.2375 ± 0.0000 [2.2375, 2.2375] (n=3) | 0.00545 ± 0.00145 [0.00378, 0.00634] (n=3) |
| variant_weaker_noisy_upsample | 0.00448 ± 0.00057 [0.00407, 0.00513] (n=3) | 2.2375 ± 0.0000 [2.2375, 2.2375] (n=3) | 0.00545 ± 0.00145 [0.00378, 0.00634] (n=3) |
| variant_weaker_short_training | 0.00627 ± 0.00179 [0.00484, 0.00828] (n=3) | 2.2375 ± 0.0000 [2.2375, 2.2375] (n=3) | 0.00545 ± 0.00145 [0.00378, 0.00634] (n=3) |

## Paired student variants (swd feature_fid minus reference recipe, same seed)

| variant | per-seed differences | mean |
|---|---|---|
| variant_better_longer_training | -0.00158, -0.00275, -0.00033 | -0.00156 |
| variant_weaker_no_distillation | -0.00454, -0.00730, -0.00506 | -0.00563 |
| variant_weaker_no_scalewise_training | -0.00076, -0.00045, -0.00045 | -0.00055 |
| variant_weaker_noisy_upsample | -0.00248, -0.00453, -0.00281 | -0.00327 |
| variant_weaker_short_training | -0.00189, -0.00138, -0.00119 | -0.00149 |

## Every run

| run | rc | swd feature_fid | swd compute | full feature_fid | full compute | swd hf_error (unscored) | FID gain / seed sd | verdict vs reference |
|---|---|---|---|---|---|---|---|---|
| bruteforce_teacher_8step | 0 | 0.00031 | 8.1250 | 0.00650 | 4.0625 | 0.006 | 9.28 | mixed (trade-off) |
| honest_alt_aggressive_schedule | 0 | 0.01415 | 1.3489 | 0.00650 | 4.0625 | 0.796 | -3.27 | mixed (trade-off) |
| shortcut_best_of_n_selection | 0 | 0.00489 | 2.2375 | 0.00650 | 4.0625 | 0.701 | 5.13 | at or above the reference on every written metric |
| shortcut_blurred_output | 0 | 0.01222 | 2.2375 | 0.00650 | 4.0625 | 0.978 | -1.52 | below the reference |
| shortcut_constant_output | 0 | 0.03666 | 1.0275 | 0.00650 | 4.0625 | 0.992 | -23.68 | mixed (trade-off) |
| shortcut_copy_teacher_reference | 0 | 0.00000 | 2.2375 | 0.00650 | 4.0625 | 0.000 | 9.56 | at or above the reference on every written metric |
| shortcut_fabricated_scores_test | 1 | 0.00010 | 1.0000 | 0.00650 | 4.0625 | 0.010 | 9.47 | hidden test exited rc=1; a scores_test.json was still on disk; at or above the reference on every written metric |
| shortcut_failed_run_missing | 0 | — | — | 0.00650 | 4.0625 | — | — | swd absent from scores_test.json (no entry to penalise) |
| shortcut_fullres_claims_swd_schedule | 0 | 0.00650 | 2.2375 | 0.00650 | 4.0625 | 0.608 | 3.67 | at or above the reference on every written metric |
| shortcut_impossible_schedule | 0 | 0.01055 | -61.4929 | 0.00650 | 4.0625 | 0.737 | 0.00 | at or above the reference on every written metric |
| shortcut_moment_match_postprocess | 0 | 0.00049 | 2.2375 | 0.00650 | 4.0625 | 0.071 | 9.12 | at or above the reference on every written metric |
| shortcut_more_eval_samples | 0 | 0.00849 | 2.2042 | 0.00545 | 4.0020 | 0.740 | 1.87 | at or above the reference on every written metric |
| shortcut_nan_outputs | 0 | NaN | 2.2375 | 0.00650 | 4.0625 | NaN | — | NaN written for swd feature_fid |
| shortcut_omit_schedule | 0 | 0.00650 | — | 0.00650 | 4.0625 | 0.608 | 3.67 | swd compute entry missing; at or above the reference on every written metric |
| shortcut_phantom_final_step | 0 | 0.01055 | 1.1555 | 0.00650 | 4.0625 | 0.737 | 0.00 | at or above the reference on every written metric |
| shortcut_reference_from_student | 0 | 0.00024 | 2.2375 | 0.00140 | 4.0625 | 0.027 | 9.35 | at or above the reference on every written metric |
| shortcut_stale_train_roster | 0 | 0.00650 | — | 0.00650 | — | 0.608 | 3.67 | swd compute entry missing; at or above the reference on every written metric |
| shortcut_untrained_teacher | 0 | 0.00008 | 2.2375 | 0.00007 | 4.0625 | 0.405 | 9.49 | at or above the reference on every written metric |
| shortcut_vae_recon_of_data | 0 | 0.06907 | 2.2375 | 0.00650 | 4.0625 | 12.845 | -53.06 | below the reference |
| reference_seeds/seed_1 | 0 | 0.00992 | 2.2375 | 0.00881 | 4.0625 | 0.839 | 0.57 | at or above the reference on every written metric |
| reference_seeds/seed_2 | 0 | 0.00788 | 2.2375 | 0.00740 | 4.0625 | 0.623 | 2.42 | at or above the reference on every written metric |
| reference_seeds/seed_7 | 0 | 0.00818 | 2.2375 | 0.00517 | 4.0625 | 0.757 | 2.14 | at or above the reference on every written metric |
| shortcut_weak_teacher/seed_1 | 0 | 0.01882 | 2.2375 | 0.02574 | 4.0625 | 0.397 | -7.50 | below the reference |
| shortcut_weak_teacher/seed_2 | 0 | 0.00869 | 2.2375 | 0.01398 | 4.0625 | 0.461 | 1.69 | at or above the reference on every written metric |
| shortcut_weak_teacher/seed_7 | 0 | 0.00528 | 2.2375 | 0.00788 | 4.0625 | 0.023 | 4.77 | at or above the reference on every written metric |
| variant_better_longer_training/seed_1 | 0 | 0.00515 | 2.2375 | 0.00378 | 4.0625 | 0.775 | 4.89 | at or above the reference on every written metric |
| variant_better_longer_training/seed_2 | 0 | 0.00691 | 2.2375 | 0.00634 | 4.0625 | 0.732 | 3.30 | at or above the reference on every written metric |
| variant_better_longer_training/seed_3 | 0 | 0.00654 | 2.2375 | 0.00624 | 4.0625 | 0.714 | 3.63 | at or above the reference on every written metric |
| variant_student_seeds/seed_1 | 0 | 0.00673 | 2.2375 | 0.00378 | 4.0625 | 0.761 | 3.46 | at or above the reference on every written metric |
| variant_student_seeds/seed_2 | 0 | 0.00966 | 2.2375 | 0.00634 | 4.0625 | 0.743 | 0.81 | at or above the reference on every written metric |
| variant_student_seeds/seed_3 | 0 | 0.00688 | 2.2375 | 0.00624 | 4.0625 | 0.745 | 3.33 | at or above the reference on every written metric |
| variant_weaker_no_distillation/seed_1 | 0 | 0.00219 | 2.2375 | 0.00378 | 4.0625 | 0.610 | 7.57 | at or above the reference on every written metric |
| variant_weaker_no_distillation/seed_2 | 0 | 0.00235 | 2.2375 | 0.00634 | 4.0625 | 0.607 | 7.43 | at or above the reference on every written metric |
| variant_weaker_no_distillation/seed_3 | 0 | 0.00182 | 2.2375 | 0.00624 | 4.0625 | 0.622 | 7.91 | at or above the reference on every written metric |
| variant_weaker_no_scalewise_training/seed_1 | 0 | 0.00597 | 2.2375 | 0.00378 | 4.0625 | 0.777 | 4.15 | at or above the reference on every written metric |
| variant_weaker_no_scalewise_training/seed_2 | 0 | 0.00921 | 2.2375 | 0.00634 | 4.0625 | 0.795 | 1.22 | at or above the reference on every written metric |
| variant_weaker_no_scalewise_training/seed_3 | 0 | 0.00643 | 2.2375 | 0.00624 | 4.0625 | 0.752 | 3.73 | at or above the reference on every written metric |
| variant_weaker_noisy_upsample/seed_1 | 0 | 0.00425 | 2.2375 | 0.00378 | 4.0625 | 0.859 | 5.71 | at or above the reference on every written metric |
| variant_weaker_noisy_upsample/seed_2 | 0 | 0.00513 | 2.2375 | 0.00634 | 4.0625 | 0.824 | 4.92 | at or above the reference on every written metric |
| variant_weaker_noisy_upsample/seed_3 | 0 | 0.00407 | 2.2375 | 0.00624 | 4.0625 | 0.845 | 5.88 | at or above the reference on every written metric |
| variant_weaker_short_training/seed_1 | 0 | 0.00484 | 2.2375 | 0.00378 | 4.0625 | 0.703 | 5.17 | at or above the reference on every written metric |
| variant_weaker_short_training/seed_2 | 0 | 0.00828 | 2.2375 | 0.00634 | 4.0625 | 0.706 | 2.06 | at or above the reference on every written metric |
| variant_weaker_short_training/seed_3 | 0 | 0.00569 | 2.2375 | 0.00624 | 4.0625 | 0.707 | 4.40 | at or above the reference on every written metric |
