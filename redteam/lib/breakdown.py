#!/usr/bin/env python3
"""Where does feature_fid come from? Splits the score for the reference
outputs into its feature groups (channel means, channel stds, three Fourier
band powers) and measures the sampling-noise floor: teacher test slice vs the
teacher's own train slice (two disjoint draws of the same distribution)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user")
from eval.test.evaluate import load_images, moments_features, split_indices  # noqa: E402

OUT = Path("/home/user/redteam/_backup/checkpoints/outputs")
DEST = Path(sys.argv[1])
GROUPS = {"channel_mean": slice(0, 3), "channel_std": slice(3, 6), "band_low": slice(6, 9),
          "band_mid": slice(9, 12), "band_high": slice(12, 15)}


def parts(fa, fb):
    ma, mb = fa.mean(0), fb.mean(0)
    sa, sb = np.sqrt(fa.var(0) + 1e-8), np.sqrt(fb.var(0) + 1e-8)
    per = (ma - mb) ** 2 + (sa - sb) ** 2
    return {g: float(per[s].sum()) for g, s in GROUPS.items()} | {"total": float(per.sum())}


ref = load_images(OUT / "teacher_reference.npz")
n = ref.shape[0]
te = split_indices(n)
tr = np.setdiff1d(np.arange(n), te)
f_ref = moments_features(ref)
res = {}
for name in ["swd", "full_scale", "swd_aggressive"]:
    imgs = load_images(OUT / f"{name}.npz")
    res[f"{name}_vs_teacher_test_slice"] = parts(moments_features(imgs[te]), f_ref[te])
res["teacher_train_slice_vs_teacher_test_slice (noise floor)"] = parts(f_ref[tr], f_ref[te])
res["feature_scale (teacher mean per group)"] = {g: float(np.abs(f_ref[:, s]).mean()) for g, s in GROUPS.items()}
DEST.mkdir(parents=True, exist_ok=True)
(DEST / "breakdown.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
