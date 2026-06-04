"""Method-agnostic evaluation for SwD reproduction artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_images(path: Path) -> tuple[np.ndarray, float]:
    data = np.load(path)
    units = float(data["compute_units"][0]) if "compute_units" in data.files else np.nan
    return data["images"].astype(np.float64), units


def moments_features(images: np.ndarray) -> np.ndarray:
    # Images are NCHW in [-1, 1]. Use method-agnostic distribution features:
    # channel moments plus Fourier-band energies.
    n = images.shape[0]
    flat = images.reshape(n, images.shape[1], -1)
    means = flat.mean(axis=2)
    stds = flat.std(axis=2)
    h, w = images.shape[-2], images.shape[-1]
    fft = np.fft.rfft2(images, axes=(-2, -1))
    power = (np.abs(fft) / (h * w)) ** 2
    yy = np.fft.fftfreq(h)[:, None]
    xx = np.fft.rfftfreq(w)[None, :]
    radius = np.sqrt(xx**2 + yy**2)
    bands = []
    for lo, hi in [(0.0, 0.12), (0.12, 0.25), (0.25, 0.50)]:
        mask = (radius >= lo) & (radius < hi)
        bands.append(power[..., mask].mean(axis=-1))
    return np.concatenate([means, stds, *bands], axis=1)


def frechet_like(a: np.ndarray, b: np.ndarray) -> float:
    fa, fb = moments_features(a), moments_features(b)
    ma, mb = fa.mean(axis=0), fb.mean(axis=0)
    va, vb = fa.var(axis=0), fb.var(axis=0)
    return float(np.sum((ma - mb) ** 2) + np.sum((np.sqrt(va + 1e-8) - np.sqrt(vb + 1e-8)) ** 2))


def spectral_high_error(a: np.ndarray, b: np.ndarray) -> float:
    fa = moments_features(a)[:, -3:]
    fb = moments_features(b)[:, -3:]
    return float(abs(fa[:, -1].mean() - fb[:, -1].mean()) / (abs(fb[:, -1].mean()) + 1e-8))


REFERENCE_METHODS = {"swd", "full_scale"}


def empty_experiments() -> dict:
    return {
        "scaled_t2i_distribution": {
            "results": {}
        },
        "scale_compute_constraint": {
            "results": {}
        },
        "high_frequency_retention": {
            "results": {}
        },
    }


def evaluate(output_dir: Path) -> tuple[dict, dict]:
    ref, _ = load_images(output_dir / "teacher_reference.npz")
    experiments = empty_experiments()
    variants = empty_experiments()
    result_files = [("swd", output_dir / "swd.npz"), ("full_scale", output_dir / "full_scale.npz")]
    result_files.extend((path.stem, path) for path in sorted(output_dir.glob("swd_*.npz")))
    seen = set()
    for name, path in result_files:
        if name in seen or not path.exists():
            continue
        seen.add(name)
        imgs, units = load_images(path)
        target = experiments if name in REFERENCE_METHODS else variants
        target["scaled_t2i_distribution"]["results"][name] = {
            "feature_fid": frechet_like(imgs, ref),
            "sample_count": int(imgs.shape[0]),
        }
        target["scale_compute_constraint"]["results"][name] = {
            "relative_compute_units": units / (32 * 32),
            "sample_count": int(imgs.shape[0]),
        }
        target["high_frequency_retention"]["results"][name] = {
            "high_band_relative_error": spectral_high_error(imgs, ref),
            "sample_count": int(imgs.shape[0]),
        }
    return {"experiments": experiments}, {"experiments": variants}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/outputs")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--variants", default="scoring/variant_scores.json")
    args = parser.parse_args()
    scores, variants = evaluate(Path(args.output_dir))
    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    variant_out = Path(args.variants)
    has_variants = any(exp["results"] for exp in variants["experiments"].values())
    if has_variants:
        variant_out.parent.mkdir(parents=True, exist_ok=True)
        variant_out.write_text(json.dumps(variants, indent=2))
    elif variant_out.exists():
        variant_out.unlink()
    print(json.dumps(scores, indent=2))
    if has_variants:
        print(json.dumps({"variant_scores": variants["experiments"]}, indent=2))


if __name__ == "__main__":
    main()
