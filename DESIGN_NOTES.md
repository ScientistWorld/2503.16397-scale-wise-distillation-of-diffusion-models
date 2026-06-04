## Stage 2 Design Handoff

Checked the train/test split for copy-paste errors, hardcoded method defaults, method coupling, leakage, metric coverage, and paper-agreement scoring. The train and test scripts both enumerate `.npz` artifacts from `checkpoints/outputs`, read `teacher_reference.npz`, and write separate `scoring/scores_train.json` / `scoring/scores_test.json` files. Neither slice imports from `method/`, and the test code does not import from the train folder.

Changed the quality scoring to better resist metric gaming. The first pass only measured one global feature-FID proxy plus compute, which a future method could potentially optimize while losing local texture or high-frequency detail. Both `eval/train/evaluate.py` and `eval/test/evaluate.py` now also emit `patch_feature_fid` and `high_frequency_error` for `scaled_t2i_distribution`. These are still artifact-only and machine-independent, but they probe the paper's "quality without high-frequency degradation" claim more directly.

Updated `scoring/reference.json` to register the new metrics and added the required `description` field to all metric definitions. Existing stored method result values were left unchanged because this design pass must not run experiments or produce new numbers.

Runtime concerns for the next iteration:
- The new metric keys are present in `reference.json`, but reference result values for `patch_feature_fid` and `high_frequency_error` are intentionally absent until a runner computes fresh train/test scores.
- The split is still sample-index based with the same artifact set on both sides. It should catch sample overfit and single-metric tuning, but it is not an OOD prompt/domain split because this scaled reproduction uses unconditional procedural teacher samples.
- `patch_feature_fid` assumes generated arrays are NCHW images of at least 8x8. This matches the current 32x32 artifacts; a future method that changes output size must still satisfy that minimum.
- `evaluate_test.sh` optionally filters to the train roster if `scoring/scores_train.json` exists. If test is run alone it will score all discovered `.npz` methods, which is acceptable but should be noted by runners comparing train/test gaps.

Fixed problems:
- Added missing metric descriptions required by the Stage 2 scoring contract.
- Added local-detail and high-frequency checks to reduce the chance that a method can game the visible global distribution proxy while degrading the scientific quality constraint.
