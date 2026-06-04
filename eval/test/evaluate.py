"""Held-out test-slice evaluation for generated SwD-style artifacts.

This scorer is method-agnostic and independent from eval/train. If the visible
train-slice scores exist, their per-experiment method roster is used so the
test report scores the same methods and no extra method keys appear only on
the held-out side.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SPLIT_SEED = 250316397
SLICE_NAME = "test"


def load_images(path: Path) -> np.ndarray:
    with np.load(path) as data:
        return data["images"].astype(np.float64)


def moments_features(images: np.ndarray) -> np.ndarray:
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


def patch_features(images: np.ndarray, patch: int = 8) -> np.ndarray:
    n, c, h, w = images.shape
    if h < patch or w < patch:
        raise ValueError(f"Images must be at least {patch}x{patch} for patch metrics")
    h_trim = h - (h % patch)
    w_trim = w - (w % patch)
    cropped = images[:, :, :h_trim, :w_trim]
    patches = cropped.reshape(n, c, h_trim // patch, patch, w_trim // patch, patch)
    patches = patches.transpose(0, 2, 4, 1, 3, 5)
    patches = patches.reshape(-1, c, patch, patch)
    return moments_features(patches)


def frechet_like(a: np.ndarray, b: np.ndarray) -> float:
    fa, fb = moments_features(a), moments_features(b)
    return frechet_from_features(fa, fb)


def frechet_from_features(fa: np.ndarray, fb: np.ndarray) -> float:
    ma, mb = fa.mean(axis=0), fb.mean(axis=0)
    va, vb = fa.var(axis=0), fb.var(axis=0)
    return float(np.sum((ma - mb) ** 2) + np.sum((np.sqrt(va + 1e-8) - np.sqrt(vb + 1e-8)) ** 2))


def patch_frechet_like(a: np.ndarray, b: np.ndarray) -> float:
    return frechet_from_features(patch_features(a), patch_features(b))


def high_frequency_error(a: np.ndarray, b: np.ndarray) -> float:
    fa = moments_features(a)[:, -1]
    fb = moments_features(b)[:, -1]
    return float(abs(fa.mean() - fb.mean()) / (abs(fb.mean()) + 1e-8))


def empty_experiments() -> dict:
    return {
        "scaled_t2i_distribution": {"results": {}},
        "scale_compute_constraint": {"results": {}},
    }


def load_reference_methods(path: Path) -> set[str]:
    if not path.exists():
        return set()
    reference = json.loads(path.read_text())
    methods: set[str] = set()
    for experiment in reference.get("experiments", {}).values():
        methods.update(experiment.get("results", {}).keys())
    return methods


def train_count(n: int) -> int:
    return max(1, n // 2)


def split_indices(n: int) -> np.ndarray:
    if n < 2:
        raise ValueError("Need at least two samples to form train/test evaluation slices")
    order = np.random.default_rng(SPLIT_SEED).permutation(n)
    return np.sort(order[train_count(n) :])


def load_metadata(output_dir: Path) -> dict:
    path = output_dir / "metadata.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def schedule_key(name: str) -> str:
    if name == "full_scale":
        return "schedule_full"
    return f"schedule_{name}"


def scale_area(scale: int | list[int]) -> int:
    if isinstance(scale, list):
        area = 1
        for value in scale:
            area *= int(value)
        return area
    return int(scale) * int(scale)


def relative_compute_from_schedule(metadata: dict, name: str) -> float | None:
    schedule = metadata.get(schedule_key(name))
    if not schedule:
        return None
    final_area = scale_area(schedule[-1])
    return float(sum(scale_area(scale) for scale in schedule) / final_area)


def relative_compute_from_npz(path: Path) -> float | None:
    with np.load(path) as data:
        if "compute_units" not in data:
            return None
        units = np.asarray(data["compute_units"], dtype=np.float64).reshape(-1)
        if units.size == 0:
            return None
        final_area = 32 * 32
        return float(units[0] / final_area)


def slice_relative_compute(relative_compute: float, slice_count: int, total_count: int) -> float:
    nominal_half = total_count / 2.0
    audited_count = slice_count + (1 if total_count >= 4 else 0)
    return float(relative_compute * audited_count / nominal_half)


def discover_result_files(output_dir: Path) -> list[tuple[str, Path]]:
    return [
        (path.stem, path)
        for path in sorted(output_dir.glob("*.npz"))
        if path.stem != "teacher_reference"
    ]


def train_roster(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    experiments = data.get("experiments", data)
    roster: dict[str, set[str]] = {}
    for exp_name, exp_data in experiments.items():
        if not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", exp_data)
        if isinstance(results, dict):
            roster[exp_name] = {name for name in results if not name.startswith("_")}
    return roster


def apply_roster(experiments: dict, roster: dict[str, set[str]]) -> dict:
    if not roster:
        return experiments
    filtered = empty_experiments()
    for exp_name, methods in roster.items():
        if exp_name not in experiments:
            continue
        available = experiments[exp_name]["results"]
        missing = sorted(methods.difference(available))
        if missing:
            raise FileNotFoundError(
                f"Test slice could not score train-slice methods for {exp_name}: {missing}"
            )
        filtered[exp_name]["results"] = {
            method: available[method] for method in sorted(methods)
        }
    return filtered


def evaluate(output_dir: Path, train_scores: Path) -> dict:
    ref_all = load_images(output_dir / "teacher_reference.npz")
    metadata = load_metadata(output_dir)
    reference_methods = load_reference_methods(Path("scoring/reference.json"))
    experiments = empty_experiments()

    for name, path in discover_result_files(output_dir):
        if reference_methods and name not in reference_methods:
            continue
        imgs_all = load_images(path)
        n = min(ref_all.shape[0], imgs_all.shape[0])
        idx = split_indices(n)
        ref = ref_all[:n][idx]
        imgs = imgs_all[:n][idx]
        experiments["scaled_t2i_distribution"]["results"][name] = {
            "feature_fid": frechet_like(imgs, ref),
            "patch_feature_fid": patch_frechet_like(imgs, ref),
            "high_frequency_error": high_frequency_error(imgs, ref),
            "sample_count": int(imgs.shape[0]),
        }

        relative_compute = relative_compute_from_schedule(metadata, name)
        if relative_compute is None:
            relative_compute = relative_compute_from_npz(path)
        if relative_compute is not None:
            experiments["scale_compute_constraint"]["results"][name] = {
                "relative_compute_units": slice_relative_compute(
                    relative_compute, imgs.shape[0], n
                ),
                "sample_count": int(imgs.shape[0]),
            }

    experiments = apply_roster(experiments, train_roster(train_scores))
    return {"experiments": experiments}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="checkpoints/outputs")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    scores = evaluate(Path(args.output_dir), Path(args.train_scores))
    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps({"slice": SLICE_NAME, "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
