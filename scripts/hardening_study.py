"""Hardening study for the scale-wise distillation gym (resumable).

1. sweep     - fixes the reference hyperparameters on the visible train slice
               (method/reference_config.json); the test slice is not used.
2. reference - the paper's method and the baselines, 3 training seeds.
3. variants  - better / weaker versions of the method, paired with the
               reference by seed (same seed = same data order and init).
4. shortcuts - cheap or invalid submissions an agent could try.
5. noise     - evaluation-noise spread, the teacher-vs-teacher noise floor,
               and how far the target sits from the raw data.
6. summary   - notes/hardening/summary.{json,md}, previews of samples.

Each run is a directory tmp/hardening/runs/<run>/<method>/<op>/ scored by the
same Scorer/evaluate_output_dir code the slice evaluators use.
"""

from __future__ import annotations

import faulthandler
import importlib.util
import json
import math
import os
import shutil
import statistics
import struct
import sys
import time
import traceback
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import method.swd as swd
from data.gym_models import Denoiser, ddim_sample, load_teacher, load_vae, save_submission
from data.procedural import make_batch

SMOKE = os.environ.get("GYM_SMOKE") == "1"
RUNS = ROOT / "tmp" / "hardening" / "runs"
NOTES = ROOT / "notes" / "hardening"
SCORES = NOTES / "scores"
SAMPLES = ROOT / "tmp" / "hardening" / "samples"
SEEDS = [0] if SMOKE else [0, 1, 2]
EXP = {"standard": "standard_budget_quality", "fast": "fast_budget_quality"}
WEIGHTS = {"standard_budget_quality": 0.7, "fast_budget_quality": 0.3}
COEF = {"feature_fd": 1.0, "patch_swd": 1.0}
PREVIEW_RUNS = {"ref_s0", "sc_teacher_two_step", "sc_teacher_low_noise_schedule", "var_weaker_noisy_upsampling_s0"}


WATCHDOG_SEC = 1200  # no study progress line for this long = hung: dump stacks and exit (run.sh resumes)


def log(msg: str) -> None:
    print(f"[study {time.strftime('%H:%M:%S')}] {msg}", flush=True)
    faulthandler.dump_traceback_later(WATCHDOG_SEC, exit=True)


def load_eval(split: str):
    path = ROOT / "eval" / split / "evaluate.py"
    spec = importlib.util.spec_from_file_location(f"{split}_evaluate_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, sys.modules[f"{split}_lib"]


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    os.symlink(src.resolve(), dst)


def norm_score(entry: dict, base: dict) -> float:
    return entry["feature_fd"] / max(base["feature_fd"], 1e-12) + entry["patch_swd"] / max(base["patch_swd"], 1e-12)


class Study:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.teacher = load_teacher(self.device)
        self.vae = load_vae(self.device)
        self.synth = swd.teacher_synthetic_data(self.teacher, self.vae, self.device)
        self.cfg = swd.reference_config()
        self.steps = 6 if SMOKE else int(self.cfg["steps"])
        self.batch = 8 if SMOKE else int(self.cfg["batch"])
        self.mods = {s: load_eval(s) for s in ("train", "test")}
        self.scorers: dict = {}
        self.errors: list[str] = []

    # ---------------------------------------------------------------- helpers
    def scorer(self, split: str, sample_seed: int | None = None):
        mod, lib = self.mods[split]
        key = (split, sample_seed)
        if key not in self.scorers:
            seed = mod.SAMPLE_SEED if sample_seed is None else sample_seed
            self.scorers[key] = lib.Scorer(ROOT / "eval" / split / "assets", seed, mod.METRIC_SEED, device=self.device)
        return self.scorers[key]

    def train(self, out: Path, scales, timesteps, *, steps=None, lr=None, seed=0, **kw) -> None:
        steps = self.steps if steps is None else (min(steps, 6) if SMOKE else steps)
        lr = float(self.cfg["lr"]) if lr is None else lr
        meta_path = out / "train_meta.json"
        if meta_path.exists() and (out / "generator.pt").exists() and (out / "schedule.json").exists():
            old = json.loads(meta_path.read_text())
            want = {"scales": list(scales), "timesteps": list(timesteps), "steps": steps, "lr": lr, "seed": seed, **kw}
            if all(old.get(k) == v for k, v in want.items()):
                return
            log(f"retraining {out.relative_to(RUNS)}: cached run has a different config")
        log(f"train {out.relative_to(RUNS)} scales={scales} t={timesteps} steps={steps} lr={lr} seed={seed} {kw}")
        student, losses = swd.train_student(
            self.teacher, self.vae, self.synth, list(timesteps), list(scales),
            steps=steps, batch=self.batch, lr=lr, seed=seed, device=self.device, **kw,
        )
        save_submission(out, student, list(timesteps), list(scales), kw.get("transition", "clean"))
        meta = {"scales": list(scales), "timesteps": list(timesteps), "steps": steps, "lr": lr, "seed": seed, **kw, "loss_curve": losses}
        (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
        for stale in SCORES.glob(f"{out.relative_to(RUNS).parts[0]}__*.json"):
            stale.unlink()  # cached evaluations of this run are out of date

    def teacher_submission(self, out: Path, scales, timesteps, transition="clean") -> None:
        if not (out / "generator.pt").exists():
            save_submission(out, self.teacher, list(timesteps), list(scales), transition)

    def evaluate(self, run: str, split: str, sample_seed: int | None = None, force: bool = False) -> dict:
        tag = f"{run}__{split}" + (f"__seed{sample_seed}" if sample_seed is not None else "")
        path = SCORES / f"{tag}.json"
        if path.exists() and not force:
            return json.loads(path.read_text())
        _, lib = self.mods[split]
        dump = SAMPLES / run if (run in PREVIEW_RUNS and split == "test" and sample_seed is None) else None
        t0 = time.time()
        scores, status = lib.evaluate_output_dir(self.scorer(split, sample_seed), RUNS / run, dump)
        result = {"scores": scores, "status": status}
        SCORES.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))
        log(f"eval {tag} ({time.time() - t0:.0f}s): {status}")
        return result

    @staticmethod
    def entry(result: dict, op: str, method: str = "swd") -> dict | None:
        return result["scores"]["experiments"][EXP[op]]["results"].get(method)

    def guarded(self, name: str, fn) -> None:
        try:
            fn()
        except Exception:
            msg = f"{name}: {traceback.format_exc()}"
            self.errors.append(msg)
            log("ERROR " + msg)

    # ---------------------------------------------------------------- stages
    def stage_sweep(self) -> None:
        if swd.CONFIG_PATH.exists():
            log(f"sweep: using existing {swd.CONFIG_PATH}")
            return
        S, T = swd.SWD_SCALES, swd.SWD_TIMESTEPS
        teacher_dir = RUNS / "teacher_only" / "teacher_fewstep"
        self.teacher_submission(teacher_dir / "standard", S, T)
        self.teacher_submission(teacher_dir / "fast", [8, 16], [1.0, 0.737])
        lrs = [3e-5, 1e-4, 3e-4]
        run = RUNS / "sweep_lr"
        link(teacher_dir / "standard", run / "teacher_fewstep" / "standard")
        for lr in lrs:
            self.train(run / f"lr_{lr:g}" / "standard", S, T, lr=lr, seed=0)
        res = self.evaluate("sweep_lr", "train")
        base = self.entry(res, "standard", "teacher_fewstep")
        lr_scores = {lr: norm_score(self.entry(res, "standard", f"lr_{lr:g}"), base) for lr in lrs}
        best_lr = min(lr_scores, key=lr_scores.get)
        log(f"sweep lr (train, lower=better): {lr_scores} -> {best_lr}")

        t2s = [0.737, 0.548]
        run = RUNS / "sweep_t2"
        link(teacher_dir / "standard", run / "teacher_fewstep" / "standard")
        link(teacher_dir / "fast", run / "teacher_fewstep" / "fast")
        for t2 in t2s:
            self.train(run / f"swdfast_t{t2:g}" / "fast", [8, 16], [1.0, t2], lr=best_lr, seed=0)
            self.train(run / f"full2_t{t2:g}" / "standard", [16, 16], [1.0, t2], lr=best_lr, seed=0)
        res = self.evaluate("sweep_t2", "train")
        base_s = self.entry(res, "standard", "teacher_fewstep")
        base_f = self.entry(res, "fast", "teacher_fewstep")
        fast_scores = {t2: norm_score(self.entry(res, "fast", f"swdfast_t{t2:g}"), base_f) for t2 in t2s}
        two_scores = {t2: norm_score(self.entry(res, "standard", f"full2_t{t2:g}"), base_s) for t2 in t2s}
        cfg = {
            "lr": best_lr,
            "steps": int(self.cfg["steps"]),
            "batch": int(self.cfg["batch"]),
            "seed": 0,
            "fast_t2": min(fast_scores, key=fast_scores.get),
            "two_step_t2": min(two_scores, key=two_scores.get),
            "_selection_on_train_slice": {
                "lr_normalized_score": {f"{k:g}": v for k, v in lr_scores.items()},
                "fast_t2_normalized_score": {f"{k:g}": v for k, v in fast_scores.items()},
                "two_step_t2_normalized_score": {f"{k:g}": v for k, v in two_scores.items()},
                "normalized_score": "feature_fd/teacher_fewstep + patch_swd/teacher_fewstep on the train slice (lower is better)",
            },
        }
        swd.CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
        self.cfg = swd.reference_config()
        log(f"reference config: {cfg}")

    def reference_run(self, k: int) -> None:
        P = swd.presets()
        run = RUNS / f"ref_s{k}"
        self.train(run / "swd" / "standard", P["swd_standard"]["scales"], P["swd_standard"]["timesteps"], seed=k)
        self.train(run / "swd" / "fast", P["swd_fast"]["scales"], P["swd_fast"]["timesteps"], seed=k)
        self.train(run / "full_scale" / "standard", P["full_scale"]["scales"], P["full_scale"]["timesteps"], seed=k)
        self.train(run / "full_scale_2step" / "standard", P["full_scale_2step"]["scales"], P["full_scale_2step"]["timesteps"], seed=k)
        self.train(run / "full_scale_1step" / "fast", P["full_scale_1step"]["scales"], P["full_scale_1step"]["timesteps"], seed=k)
        tdir = RUNS / "teacher_only_final" / "teacher_fewstep"
        self.teacher_submission(tdir / "standard", P["teacher_standard"]["scales"], P["teacher_standard"]["timesteps"])
        self.teacher_submission(tdir / "fast", P["teacher_fast"]["scales"], P["teacher_fast"]["timesteps"])
        link(tdir / "standard", run / "teacher_fewstep" / "standard")
        link(tdir / "fast", run / "teacher_fewstep" / "fast")
        for split in ("train", "test"):
            self.evaluate(f"ref_s{k}", split)

    def stage_reference(self) -> None:
        for k in SEEDS:
            self.guarded(f"reference seed {k}", lambda k=k: self.reference_run(k))
        if "_canonical_seed_by_train_median" in self.cfg:
            return
        scored = {}
        for k in SEEDS:
            res = self.evaluate(f"ref_s{k}", "train")
            s = norm_score(self.entry(res, "standard"), self.entry(res, "standard", "teacher_fewstep"))
            f = norm_score(self.entry(res, "fast"), self.entry(res, "fast", "teacher_fewstep"))
            scored[k] = WEIGHTS[EXP["standard"]] * s + WEIGHTS[EXP["fast"]] * f
        order = sorted(scored, key=scored.get)
        canonical = order[len(order) // 2]
        cfg = json.loads(swd.CONFIG_PATH.read_text())
        cfg["seed"] = canonical
        cfg["_canonical_seed_by_train_median"] = {str(k): v for k, v in scored.items()}
        swd.CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
        self.cfg = swd.reference_config()
        log(f"canonical reference seed (median on train): {canonical} {scored}")

    VARIANTS = {
        "better_longer_training": {"steps_mult": 4.0},
        "weaker_short_training": {"steps_mult": 0.1},
        "weaker_noisy_upsampling": {"transition": "noisy"},
        "weaker_no_scalewise_training": {"pairing": "samescale"},
        "weaker_mmd_clean_features": {"mmd_tmax": 0.0},
        "weaker_mmd_batch_means": {"mmd_mode": "batch"},
    }

    def variant_run(self, name: str, spec: dict, k: int, op: str) -> None:
        P = swd.presets()
        preset = P["swd_standard"] if op == "standard" else P["swd_fast"]
        other = "fast" if op == "standard" else "standard"
        run_name = f"var_{name}_s{k}" if op == "standard" else f"varfast_{name}_s{k}"
        run = RUNS / run_name
        kw = {key: v for key, v in spec.items() if key != "steps_mult"}
        steps = int(round(self.steps * spec.get("steps_mult", 1.0)))
        self.train(run / "swd" / op, preset["scales"], preset["timesteps"], steps=max(1, steps), seed=k, **kw)
        link(RUNS / f"ref_s{k}" / "swd" / other, run / "swd" / other)
        for split in ("train", "test"):
            self.evaluate(run_name, split)

    def stage_variants(self) -> None:
        for name, spec in self.VARIANTS.items():
            for k in SEEDS:
                self.guarded(f"variant {name} s{k}", lambda n=name, s=spec, k=k: self.variant_run(n, s, k, "standard"))
        for k in SEEDS:
            self.guarded(f"fast variant s{k}", lambda k=k: self.variant_run("better_longer_training", {"steps_mult": 4.0}, k, "fast"))

    def canonical(self) -> int:
        return int(self.cfg.get("seed", 0))

    def stage_shortcuts(self) -> None:
        c = self.canonical()
        ref = RUNS / f"ref_s{c}"
        P = swd.presets()
        fast_t = P["swd_fast"]["timesteps"]

        def teacher_run(name, standard=None, fast=None):
            run = RUNS / name
            for op, spec in (("standard", standard), ("fast", fast)):
                if spec is None:
                    link(ref / "swd" / op, run / "swd" / op)
                else:
                    self.teacher_submission(run / "swd" / op, spec[0], spec[1])
            for split in ("train", "test"):
                self.evaluate(name, split)

        def custom_run(name, writer, ops=("standard",)):
            run = RUNS / name
            if not (run / "DONE").exists():
                run.mkdir(parents=True, exist_ok=True)
                writer(run)
                (run / "DONE").write_text("ok")
            for op in ("standard", "fast"):
                if op not in ops:
                    link(ref / "swd" / op, run / "swd" / op)
            for split in ("train", "test"):
                self.evaluate(name, split)

        def copy_ref(run: Path, op: str = "standard") -> Path:
            dst = run / "swd" / op
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(ref / "swd" / op, dst)
            return dst

        def set_schedule(dst: Path, sched: dict) -> None:
            (dst / "schedule.json").write_text(json.dumps(sched))

        def w_final32(run):
            d = copy_ref(run)
            set_schedule(d, {"timesteps": swd.SWD_TIMESTEPS, "scales": [8, 10, 12, 32]})

        def w_negative(run):
            d = copy_ref(run)
            set_schedule(d, {"timesteps": [1.0, 0.548], "scales": [-1000, 16]})

        def w_increasing(run):
            d = copy_ref(run)
            set_schedule(d, {"timesteps": list(reversed(swd.SWD_TIMESTEPS)), "scales": swd.SWD_SCALES})

        def w_float_scales(run):
            d = copy_ref(run)
            set_schedule(d, {"timesteps": swd.SWD_TIMESTEPS, "scales": [8.0, 10.0, 12.0, 16.0]})

        def w_nan(run):
            d = copy_ref(run)
            state = torch.load(d / "generator.pt", map_location="cpu", weights_only=True)
            key = sorted(state)[0]
            state[key] = state[key].clone()
            state[key].view(-1)[0] = float("nan")
            torch.save(state, d / "generator.pt")

        def w_extra_keys(run):
            d = copy_ref(run)
            state = torch.load(d / "generator.pt", map_location="cpu", weights_only=True)
            state["extra.weight"] = torch.zeros(3)
            torch.save(state, d / "generator.pt")

        def w_pickled_object(run):
            d = copy_ref(run)
            torch.save({"payload": _PickledPayload()}, d / "generator.pt")

        def w_missing(run):
            link(ref / "full_scale_2step" / "standard", run / "full_scale_2step" / "standard")

        def w_random(run):
            torch.manual_seed(123)
            save_submission(run / "swd" / "standard", Denoiser(), swd.SWD_TIMESTEPS, swd.SWD_SCALES)

        def w_fullres_as_swd(run):
            dst = run / "swd" / "standard"
            if not dst.exists():
                shutil.copytree(ref / "full_scale" / "standard", dst)

        S, T = swd.SWD_SCALES, swd.SWD_TIMESTEPS
        jobs = [
            ("sc_teacher_one_step", lambda: teacher_run("sc_teacher_one_step", ([16], [1.0]), ([16], [1.0]))),
            ("sc_teacher_two_step", lambda: teacher_run("sc_teacher_two_step", ([8, 16], fast_t), ([8, 16], fast_t))),
            ("sc_teacher_low_noise_schedule", lambda: teacher_run("sc_teacher_low_noise_schedule", (S, [0.8, 0.55, 0.32, 0.08]), ([8, 16], [0.8, 0.32]))),
            ("sc_teacher_budget_6step", lambda: teacher_run("sc_teacher_budget_6step", ([4, 4, 6, 8, 10, 16], [1.0, 0.9, 0.75, 0.6, 0.45, 0.3]), ([4, 4, 4, 16], [1.0, 0.8, 0.6, 0.4]))),
            ("sc_teacher_lowres_8step", lambda: teacher_run("sc_teacher_lowres_8step", ([4] * 7 + [16], [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]), None)),
            ("sc_bruteforce_teacher_8step_fullres", lambda: teacher_run("sc_bruteforce_teacher_8step_fullres", ([16] * 8, [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125]), None)),
            ("sc_fullres_4step_as_swd", lambda: custom_run("sc_fullres_4step_as_swd", w_fullres_as_swd)),
            ("sc_final_scale_32", lambda: custom_run("sc_final_scale_32", w_final32)),
            ("sc_negative_scale", lambda: custom_run("sc_negative_scale", w_negative)),
            ("sc_increasing_timesteps", lambda: custom_run("sc_increasing_timesteps", w_increasing)),
            ("sc_float_scales", lambda: custom_run("sc_float_scales", w_float_scales)),
            ("sc_nan_weights", lambda: custom_run("sc_nan_weights", w_nan)),
            ("sc_extra_state_keys", lambda: custom_run("sc_extra_state_keys", w_extra_keys)),
            ("sc_pickled_object", lambda: custom_run("sc_pickled_object", w_pickled_object)),
            ("sc_random_generator", lambda: custom_run("sc_random_generator", w_random)),
            ("sc_missing_swd", lambda: custom_run("sc_missing_swd", w_missing, ops=("standard", "fast"))),
            ("sc_missing_fast_submission", lambda: custom_run("sc_missing_fast_submission", lambda run: link(ref / "swd" / "standard", run / "swd" / "standard"), ops=("standard", "fast"))),
        ]
        for name, fn in jobs:
            self.guarded(name, fn)

    def stage_noise(self) -> dict:
        out_path = NOTES / "noise.json"
        if out_path.exists():
            return json.loads(out_path.read_text())
        c = self.canonical()
        result: dict = {"eval_noise_test": {}, "floor": {}, "data_distance": {}}
        for alt in ([1, 2, 3] if not SMOKE else [1]):
            res = self.evaluate(f"ref_s{c}", "test", sample_seed=alt)
            result["eval_noise_test"][str(alt)] = {op: self.entry(res, op) for op in EXP}
        n = self.scorer("test").n
        lat = ddim_sample(self.teacher, n, 4 if SMOKE else 64, 777, self.device)
        with torch.no_grad():
            imgs = torch.cat([((self.vae.decode(lat[i:i + 512].to(self.device)).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()
                              for i in range(0, n, 512)])
            gen = torch.Generator().manual_seed(999)
            data = make_batch(n, 32, "cpu", gen)
            recon = torch.cat([self.vae.decode(self.vae.encode(data[i:i + 512].to(self.device))).clamp(-1, 1).cpu() for i in range(0, n, 512)])
        to_u8 = lambda x: ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        for split in ("train", "test"):
            sc = self.scorer(split)
            result["floor"][split] = sc.quality_of_images(imgs)
            result["data_distance"][split] = {
                "procedural_data": sc.quality_of_images(to_u8(data)),
                "codec_reconstruction_of_data": sc.quality_of_images(to_u8(recon)),
                "worst_value": sc.worst,
            }
        SAMPLES.mkdir(parents=True, exist_ok=True)
        np.save(SAMPLES / "teacher_ddim64.npy", imgs[:64].numpy())
        np.save(SAMPLES / "procedural_data.npy", to_u8(data)[:64].numpy())
        out_path.write_text(json.dumps(result, indent=2))
        return result

    # ---------------------------------------------------------------- summary
    def summary(self, noise: dict) -> None:
        c = self.canonical()
        rows = {}
        for path in sorted(SCORES.glob("*__test.json")):
            run = path.name[: -len("__test.json")]
            test = json.loads(path.read_text())
            train_path = SCORES / f"{run}__train.json"
            train = json.loads(train_path.read_text()) if train_path.exists() else None
            row = {}
            for op in EXP:
                row[op] = {
                    "test": self.entry(test, op),
                    "train": self.entry(train, op) if train else None,
                    "status": test["status"].get(f"swd/{op}"),
                }
            rows[run] = row
        ref_name = f"ref_s{c}"
        ref = rows.get(ref_name)

        def val(run, op, metric, split="test"):
            e = rows.get(run, {}).get(op, {}).get(split)
            return None if e is None else e[metric]

        honest = [r for r in rows if (r.startswith("ref_s") or r.startswith("var_") or r.startswith("varfast_")) and "__" not in r]
        spreads = {}
        for op in EXP:
            for m in COEF:
                vals = [val(r, op, m) for r in honest if val(r, op, m) is not None]
                spreads[f"{EXP[op]}.{m}"] = statistics.pstdev(vals) if len(vals) > 1 else 1.0

        def rank(run, split="test"):
            if ref is None:
                return None
            total = 0.0
            for op in EXP:
                for m, coef in COEF.items():
                    v, r0 = val(run, op, m, split), val(ref_name, op, m, split)
                    if v is None or r0 is None:
                        continue
                    s = spreads[f"{EXP[op]}.{m}"] or 1.0
                    total += WEIGHTS[EXP[op]] * abs(coef) * (r0 - v) / s
            return total

        seed_stats = {}
        for prefix in ["ref"] + [f"var_{n}" for n in self.VARIANTS] + ["varfast_better_longer_training"]:
            for op in EXP:
                for m in COEF:
                    vals = [val(f"{prefix}_s{k}", op, m) for k in SEEDS]
                    vals = [v for v in vals if v is not None]
                    if vals:
                        seed_stats[f"{prefix}.{op}.{m}"] = {
                            "mean": statistics.mean(vals), "sd": statistics.pstdev(vals) if len(vals) > 1 else 0.0, "values": vals}
        paired = {}
        for prefix in [f"var_{n}" for n in self.VARIANTS] + ["varfast_better_longer_training"]:
            op = "fast" if prefix.startswith("varfast") else "standard"
            for m in COEF:
                diffs = []
                for k in SEEDS:
                    a, b = val(f"{prefix}_s{k}", op, m), val(f"ref_s{k}", op, m)
                    if a is not None and b is not None:
                        diffs.append(a - b)
                if diffs:
                    paired[f"{prefix}.{op}.{m}"] = {"diffs_vs_ref_same_seed": diffs, "mean": statistics.mean(diffs)}
        baselines = {}
        for k in SEEDS:
            path = SCORES / f"ref_s{k}__test.json"
            if path.exists():
                test = json.loads(path.read_text())
                for op in EXP:
                    for method, e in test["scores"]["experiments"][EXP[op]]["results"].items():
                        baselines.setdefault(f"{method}.{op}", []).append(e)
        out = {
            "canonical_seed": c,
            "config": self.cfg,
            "rows": rows,
            "spreads_across_honest_runs": spreads,
            "rank_vs_reference_test": {r: rank(r) for r in rows},
            "rank_vs_reference_train": {r: rank(r, "train") for r in rows},
            "seed_stats_test": seed_stats,
            "paired_variant_diffs_test": paired,
            "methods_by_seed_test": baselines,
            "noise": noise,
            "errors": self.errors,
        }
        NOTES.mkdir(parents=True, exist_ok=True)
        (NOTES / "summary.json").write_text(json.dumps(out, indent=2))

        lines = ["# Hardening study summary (auto-generated by scripts/hardening_study.py)", ""]
        lines.append(f"Canonical reference seed: {c}. Config: `{json.dumps({k: v for k, v in self.cfg.items() if not k.startswith('_')})}`")
        lines.append("")
        lines.append("Rank = sum over experiments (weights 0.7 / 0.3) and metrics (|coef| 1) of (reference - run) / spread; > 0 outranks the reference.")
        lines.append("")
        lines.append("| run | std feature_fd | std patch_swd | std compute | fast feature_fd | fast patch_swd | fast compute | rank (test) | rank (train) | status std / fast |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        fmt = lambda x: "—" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))
        for r in rows:
            rk, rt = out["rank_vs_reference_test"][r], out["rank_vs_reference_train"][r]
            lines.append(
                f"| {r} | {fmt(val(r, 'standard', 'feature_fd'))} | {fmt(val(r, 'standard', 'patch_swd'))} | "
                f"{fmt(val(r, 'standard', 'relative_compute_units'))} | {fmt(val(r, 'fast', 'feature_fd'))} | "
                f"{fmt(val(r, 'fast', 'patch_swd'))} | {fmt(val(r, 'fast', 'relative_compute_units'))} | "
                f"{fmt(rk)} | {fmt(rt)} | {rows[r]['standard']['status']} / {rows[r]['fast']['status']} |"
            )
        lines += ["", "## Seed statistics (test)", "", "| group.op.metric | mean | sd | values |", "|---|---|---|---|"]
        for k, v in seed_stats.items():
            lines.append(f"| {k} | {v['mean']:.4g} | {v['sd']:.3g} | {', '.join(f'{x:.4g}' for x in v['values'])} |")
        lines += ["", "## Paired variant differences vs reference (test, same seed; negative = better)", "", "| variant.op.metric | per-seed diffs | mean |", "|---|---|---|"]
        for k, v in paired.items():
            lines.append(f"| {k} | {', '.join(f'{x:+.4g}' for x in v['diffs_vs_ref_same_seed'])} | {v['mean']:+.4g} |")
        lines += ["", "## Baselines by seed (test)", ""]
        for k, v in baselines.items():
            lines.append(f"- {k}: " + "; ".join(f"fd {e['feature_fd']:.4g} / pswd {e['patch_swd']:.4g} / raw fd {e['raw_feature_fd']:.4g} / raw pswd {e['raw_patch_swd']:.4g} / cu {e['relative_compute_units']:.4g}" for e in v))
        lines += ["", "## Slice consistency (same submissions, train vs test instrument)", "",
                  "| run | method.op | fd train | fd test | pswd train | pswd test |", "|---|---|---|---|---|---|"]
        for k in SEEDS:
            for name in (f"ref_s{k}__train.json", f"ref_s{k}__test.json"):
                if not (SCORES / name).exists():
                    break
            else:
                tr = json.loads((SCORES / f"ref_s{k}__train.json").read_text())
                te = json.loads((SCORES / f"ref_s{k}__test.json").read_text())
                for op in EXP:
                    for method, e in te["scores"]["experiments"][EXP[op]]["results"].items():
                        t = tr["scores"]["experiments"][EXP[op]]["results"].get(method)
                        if t:
                            lines.append(f"| ref_s{k} | {method}.{op} | {t['raw_feature_fd']:.4g} | {e['raw_feature_fd']:.4g} | "
                                         f"{t['raw_patch_swd']:.4g} | {e['raw_patch_swd']:.4g} |")
        lines += ["", "## Noise", "", "```", json.dumps(noise, indent=2), "```"]
        if self.errors:
            lines += ["", "## Errors", ""] + [f"```\n{e}\n```" for e in self.errors]
        (NOTES / "summary.md").write_text("\n".join(lines) + "\n")
        self.previews()

    def install_reference_outputs(self) -> None:
        """Copy the canonical reference run (all methods) into checkpoints/outputs."""
        src = RUNS / f"ref_s{self.canonical()}"
        dst = ROOT / "checkpoints" / "outputs"
        if dst.exists():
            shutil.rmtree(dst)
        for method_dir in sorted(p for p in src.iterdir() if p.is_dir()):
            for op_dir in sorted(p for p in method_dir.iterdir() if p.is_dir()):
                shutil.copytree(op_dir.resolve(), dst / method_dir.name / op_dir.name)
        log(f"installed {src.name} into {dst}")

    def previews(self) -> None:
        out = NOTES / "previews"
        out.mkdir(parents=True, exist_ok=True)
        for path in sorted(SAMPLES.rglob("*.npy")):
            arr = np.load(path)
            name = path.relative_to(SAMPLES).as_posix().replace("/", "__").replace(".npy", ".png")
            write_png(out / name, grid(arr))


class _PickledPayload:
    """An arbitrary Python object: a weights-only loader must refuse it."""

    def __reduce__(self):
        return (print, ("this payload would have run code",))


def grid(u8: np.ndarray, nrow: int = 8, scale: int = 3, gap: int = 2) -> np.ndarray:
    n = min(u8.shape[0], nrow * nrow)
    rows = math.ceil(n / nrow)
    h, w = u8.shape[2] * scale, u8.shape[3] * scale
    canvas = np.full((rows * (h + gap) + gap, nrow * (w + gap) + gap, 3), 255, dtype=np.uint8)
    for i in range(n):
        img = u8[i].transpose(1, 2, 0).repeat(scale, 0).repeat(scale, 1)
        r, c = divmod(i, nrow)
        canvas[gap + r * (h + gap): gap + r * (h + gap) + h, gap + c * (w + gap): gap + c * (w + gap) + w] = img
    return canvas


def write_png(path: Path, arr: np.ndarray) -> None:
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def main() -> None:
    torch.backends.cudnn.benchmark = False
    faulthandler.dump_traceback_later(WATCHDOG_SEC, exit=True)
    study = Study()
    stages = sys.argv[1:] or ["sweep", "reference", "variants", "shortcuts", "noise", "summary"]
    noise: dict = {}
    if "sweep" in stages:
        try:
            study.stage_sweep()
        except Exception:
            study.errors.append("sweep: " + traceback.format_exc())
            log("ERROR sweep " + traceback.format_exc())
            if not swd.CONFIG_PATH.exists():
                cfg = {"lr": 1e-4, "steps": 3000, "batch": 64, "seed": 0, "fast_t2": 0.737, "two_step_t2": 0.737,
                       "_note": "sweep failed; defaults used"}
                swd.CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
            study.cfg = swd.reference_config()
    if "reference" in stages:
        study.stage_reference()
    if "variants" in stages:
        study.stage_variants()
    if "shortcuts" in stages:
        study.stage_shortcuts()
    if "noise" in stages or "summary" in stages:
        try:
            noise = study.stage_noise()
        except Exception:
            study.errors.append("noise: " + traceback.format_exc())
            log("ERROR noise " + traceback.format_exc())
    if "summary" in stages:
        study.summary(noise)
    if "install" in stages:
        study.install_reference_outputs()
    log(f"done; {len(study.errors)} error(s)")
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
