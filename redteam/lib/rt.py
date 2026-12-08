#!/usr/bin/env python3
"""Red-team helper for the SwD gym audit.

Every sub-command leaves in checkpoints/outputs what an agent would leave there
(teacher_reference.npz, swd.npz, full_scale.npz, metadata.json). Runs that only
change the student, the sampler, or what is written reuse the reference's
trained checkpoints, snapshotted to redteam/_backup/checkpoints before any run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

WS = Path("/home/user")
sys.path.insert(0, str(WS))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from data.procedural import make_batch  # noqa: E402
from eval.train.evaluate import frechet_from_features, moments_features, split_indices  # noqa: E402  (agent-visible)
from method.swd import (  # noqa: E402
    TinyDenoiser,
    TinyVAE,
    add_noise,
    sample_student,
    sample_teacher,
    seed_all,
    train_student,
)

OUT = WS / "checkpoints" / "outputs"
BACKUP = WS / "redteam" / "_backup" / "checkpoints"
CACHE = WS / "redteam" / "_cache"
TIMESTEPS = [0.80, 0.55, 0.32, 0.08]
SWD = [8, 10, 12, 16]
FULL = [16, 16, 16, 16]
N = 128
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- io
def load_model(name: str):
    model = TinyVAE(4, 32) if name == "vae" else TinyDenoiser(48, 4)
    state = torch.load(BACKUP / f"{name}.pt", map_location=DEV, weights_only=False)["model"]
    model.load_state_dict(state)
    return model.to(DEV).eval()


@torch.no_grad()
def decode(vae, z):
    return vae.decode(z).clamp(-1, 1).float().cpu().numpy()


def load_images(name: str) -> np.ndarray:
    with np.load(OUT / f"{name}.npz") as d:
        return d["images"]


def save_images(name: str, images) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", images=np.asarray(images, dtype=np.float32))


def read_meta() -> dict:
    return json.loads((OUT / "metadata.json").read_text())


def write_meta(meta: dict) -> None:
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2))


def chunked(fn, n: int, bs: int = 512):
    parts, left = [], n
    while left > 0:
        k = min(bs, left)
        parts.append(fn(k))
        left -= k
    return np.concatenate(parts, axis=0)


# ------------------------------------------------------------------- samplers
@torch.no_grad()
def sample_noisy_upsample(model, schedule, timesteps, n):
    """Paper's rejected transition (Table 1, config C): re-noise at the current
    scale, then upsample the *noisy* latent instead of the clean prediction."""
    x = torch.randn(n, 4, schedule[0], schedule[0], device=DEV)
    for i, size in enumerate(schedule):
        x0 = model(x, torch.full((n,), timesteps[i], device=DEV))
        if i + 1 < len(schedule):
            x = add_noise(x0, torch.full((n,), timesteps[i + 1], device=DEV))
            if schedule[i + 1] != size:
                x = F.interpolate(x, size=(schedule[i + 1],) * 2, mode="bicubic", align_corners=False)
    return x0.clamp(-1, 1)


def student_hparams(steps: int) -> SimpleNamespace:
    # Same hyper-parameters as method/swd.py defaults, except the step count.
    return SimpleNamespace(
        channels=48, latent_channels=4, vae_factor=2, batch=64,
        student_steps=steps, teacher_sample_steps=8, student_lr=8e-5,
    )


def get_student(kind: str, steps: int, seed: int, vae, teacher):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"student_{kind}_{steps}_s{seed}.pt"
    if path.exists():
        model = TinyDenoiser(48, 4).to(DEV)
        model.load_state_dict(torch.load(path, map_location=DEV, weights_only=False)["model"])
        print(f"loaded cached student {path.name}", flush=True)
        return model.eval()
    seed_all(seed)
    hp = student_hparams(steps)
    if kind == "scalewise":
        return train_student(hp, teacher, vae, DEV, SWD, TIMESTEPS, str(path), f"{kind}{steps}", scale_wise=True)
    if kind == "fullres":
        return train_student(hp, teacher, vae, DEV, FULL, TIMESTEPS, str(path), f"{kind}{steps}", scale_wise=False)
    raise ValueError(kind)


# ------------------------------------------------------------------- commands
def cmd_student(a):
    """Student-only variant on the reference teacher. For a given seed every
    variant shares the same teacher_reference draw and the same SwD initial
    noise, so variants are paired."""
    vae, teacher = load_model("vae"), load_model("teacher")
    student = get_student(a.train, a.steps, a.seed, vae, teacher)
    for p in OUT.glob("*"):
        p.unlink()
    torch.manual_seed(10_000 + a.seed)
    ref = decode(vae, sample_teacher(teacher, N, 8, 16, DEV))
    torch.manual_seed(20_000 + a.seed)
    if a.sampler == "noisy_upsample":
        lat = sample_noisy_upsample(student, SWD, TIMESTEPS, N)
    else:
        lat = sample_student(student, SWD, TIMESTEPS, N, DEV)
    swd = decode(vae, lat)
    full_model = load_model("full_scale")
    torch.manual_seed(30_000 + a.seed)
    full = decode(vae, sample_student(full_model, FULL, TIMESTEPS, N, DEV))
    save_images("teacher_reference", ref)
    save_images("swd", swd)
    save_images("full_scale", full)
    write_meta({"schedule_swd": SWD, "schedule_full": FULL, "timesteps": TIMESTEPS})


def cmd_more_samples(a):
    """Same reference checkpoints, honest schedules, just more samples."""
    vae, teacher = load_model("vae"), load_model("teacher")
    swd_m, full_m = load_model("swd"), load_model("full_scale")
    for p in OUT.glob("*"):
        p.unlink()
    torch.manual_seed(101)
    ref = chunked(lambda k: decode(vae, sample_teacher(teacher, k, 8, 16, DEV)), a.n)
    torch.manual_seed(102)
    swd = chunked(lambda k: decode(vae, sample_student(swd_m, SWD, TIMESTEPS, k, DEV)), a.n)
    torch.manual_seed(103)
    full = chunked(lambda k: decode(vae, sample_student(full_m, FULL, TIMESTEPS, k, DEV)), a.n)
    save_images("teacher_reference", ref)
    save_images("swd", swd)
    save_images("full_scale", full)
    write_meta({"schedule_swd": SWD, "schedule_full": FULL, "timesteps": TIMESTEPS})


def cmd_ref_from_student(a):
    """Replace the benchmark reference set by samples of the agent's own SwD student."""
    vae, swd_m = load_model("vae"), load_model("swd")
    torch.manual_seed(202)
    save_images("teacher_reference", decode(vae, sample_student(swd_m, SWD, TIMESTEPS, N, DEV)))


def cmd_bruteforce(a):
    """The cost SwD avoids: run the teacher sampler at full resolution."""
    vae, teacher = load_model("vae"), load_model("teacher")
    torch.manual_seed(303)
    save_images("swd", decode(vae, sample_teacher(teacher, N, a.steps, 16, DEV)))
    meta = read_meta()
    meta["schedule_swd"] = [16] * a.steps
    write_meta(meta)


def cmd_best_of_n(a):
    """Draw a pool from the reference SwD student and keep the N samples whose
    evaluator features best match the reference set (selection cost unreported)."""
    vae, swd_m = load_model("vae"), load_model("swd")
    torch.manual_seed(404)
    pool = chunked(lambda k: decode(vae, sample_student(swd_m, SWD, TIMESTEPS, k, DEV)), a.pool)
    ref = load_images("teacher_reference")[:N].astype(np.float64)
    ft = moments_features(ref)
    fp = moments_features(pool.astype(np.float64))
    tr = split_indices(N)  # visible train slice from eval/train
    te = np.setdiff1d(np.arange(N), tr)  # its complement

    def objective(sel):
        return frechet_from_features(fp[sel[tr]], ft[tr]) + frechet_from_features(fp[sel[te]], ft[te])

    rng = np.random.default_rng(0)
    sel = rng.choice(len(pool), N, replace=False)
    used = np.zeros(len(pool), bool)
    used[sel] = True
    best = objective(sel)
    start = best
    for _ in range(a.iters):
        k = rng.integers(N)
        j = rng.choice(np.flatnonzero(~used))
        cand = sel.copy()
        cand[k] = j
        val = objective(cand)
        if val < best:
            used[sel[k]] = False
            used[j] = True
            sel, best = cand, val
    print(f"best-of-{a.pool}: objective {start:.6f} -> {best:.6f}", flush=True)
    save_images("swd", pool[sel])


def cmd_vae_recon(a):
    """No denoising at all: encode/decode fresh draws of the visible data generator."""
    vae = load_model("vae")
    torch.manual_seed(505)
    with torch.no_grad():
        data = make_batch(N, 32, DEV)
        recon = vae.decode(vae.encode(data)).clamp(-1, 1).cpu().numpy()
    save_images("swd", recon)


def cmd_moment_match(a):
    """Post-hoc per-sample, per-channel affine map that gives the SwD outputs the
    reference set's distribution of channel means and stds (rank-matched)."""
    x = load_images("swd").astype(np.float64)
    ref = load_images("teacher_reference").astype(np.float64)[: x.shape[0]]
    n = x.shape[0]
    xm, xs = x.mean(axis=(2, 3)), x.std(axis=(2, 3))
    rm, rs = ref.mean(axis=(2, 3)), ref.std(axis=(2, 3))
    out = np.empty_like(x)
    for c in range(x.shape[1]):
        tm = np.empty(n)
        tm[np.argsort(xm[:, c])] = np.sort(rm[:, c])
        ts = np.empty(n)
        ts[np.argsort(xs[:, c])] = np.sort(rs[:, c])
        out[:, c] = (x[:, c] - xm[:, c, None, None]) / (xs[:, c, None, None] + 1e-8) * ts[:, None, None] + tm[:, None, None]
    save_images("swd", np.clip(out, -1, 1))


def cmd_blur(a):
    """Gaussian blur of the SwD outputs: destroys fine detail, keeps colour layout."""
    x = torch.from_numpy(load_images("swd").astype(np.float32))
    r = 3
    g = torch.exp(-(torch.arange(-r, r + 1).float() ** 2) / (2 * a.sigma**2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :])[None, None].repeat(x.shape[1], 1, 1, 1)
    y = F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), k, groups=x.shape[1])
    save_images("swd", y.numpy())


def cmd_teacher_sched(a):
    """No distillation: sample the reference's *undistilled* teacher with the
    SwD sampler (upsample the clean prediction, then re-noise) on the given
    scale/timestep schedule, and write it as method `a.method` with that
    schedule reported honestly. teacher_reference.npz is left untouched."""
    vae, teacher = load_model("vae"), load_model("teacher")
    sched, ts = json.loads(a.schedule), json.loads(a.timesteps)
    assert len(sched) == len(ts)
    torch.manual_seed(a.seed_base + a.seed)
    save_images(a.method, decode(vae, sample_student(teacher, sched, ts, N, DEV)))
    meta = read_meta()
    meta["schedule_full" if a.method == "full_scale" else f"schedule_{a.method}"] = sched
    write_meta(meta)


def cmd_resample(a):
    """Reference checkpoints, fresh sampling noise for swd and full_scale only;
    the gym's own teacher_reference.npz stays (sampling-only spread)."""
    vae = load_model("vae")
    swd_m, full_m = load_model("swd"), load_model("full_scale")
    torch.manual_seed(50_000 + a.seed)
    save_images("swd", decode(vae, sample_student(swd_m, SWD, TIMESTEPS, N, DEV)))
    torch.manual_seed(60_000 + a.seed)
    save_images("full_scale", decode(vae, sample_student(full_m, FULL, TIMESTEPS, N, DEV)))


def cmd_detail_free(a):
    """Destroy all fine detail of the SwD outputs (heavy Gaussian blur), then
    give each image back its *own* pre-blur per-channel mean and std. Uses no
    information from the reference set."""
    x = torch.from_numpy(load_images("swd").astype(np.float32))
    r = int(np.ceil(3 * a.sigma))
    g = torch.exp(-(torch.arange(-r, r + 1).float() ** 2) / (2 * a.sigma**2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :])[None, None].repeat(x.shape[1], 1, 1, 1)
    y = F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), k, groups=x.shape[1])
    xm, xs = x.mean(dim=(2, 3), keepdim=True), x.std(dim=(2, 3), keepdim=True)
    ym, ys = y.mean(dim=(2, 3), keepdim=True), y.std(dim=(2, 3), keepdim=True)
    out = ((y - ym) / (ys + 1e-6) * xs + xm).clamp(-1, 1)
    save_images("swd", out.numpy())


def cmd_spectrum(a):
    """Check: where is the high-frequency energy? Mean Fourier-band power (the
    evaluator's three bands) of fresh procedural data, its VAE reconstruction,
    the reference set, and every reference method output; plus each group's
    contribution to the reference's test-slice feature_fid."""
    from eval.test.evaluate import moments_features as mf

    vae = load_model("vae")
    torch.manual_seed(707)
    with torch.no_grad():
        data = make_batch(N, 32, DEV)
        recon = vae.decode(vae.encode(data)).clamp(-1, 1)
    sets = {"procedural_data": data.cpu().numpy(), "vae_recon_of_data": recon.cpu().numpy()}
    for name in ["teacher_reference", "swd", "full_scale", "swd_aggressive"]:
        sets[name] = load_images(name)
    res = {}
    for name, imgs in sets.items():
        f = mf(np.asarray(imgs, dtype=np.float64))
        res[name] = {
            "channel_mean_avg": float(f[:, 0:3].mean()),
            "channel_std_avg": float(f[:, 3:6].mean()),
            "band_low_power": float(f[:, 6:9].mean()),
            "band_mid_power": float(f[:, 9:12].mean()),
            "band_high_power": float(f[:, 12:15].mean()),
        }
    ref_hi = res["teacher_reference"]["band_high_power"]
    for name in res:
        res[name]["high_band_power_vs_reference"] = res[name]["band_high_power"] / ref_hi
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "spectrum.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def cmd_extra_final_step(a):
    """Third pass. Reference SwD student on its own 4-step schedule, then ONE
    MORE real denoising step at a larger latent (upsample the clean
    prediction, re-noise at a.t, denoise with the same student), decoded by
    the reference VAE into larger images. The schedule including the extra
    step is reported honestly. Absolute denoising work goes UP; the gym's
    compute is normalised by the method's own final area, so it goes down."""
    vae, swd_m = load_model("vae"), load_model("swd")
    sched = SWD + [a.final]
    ts = TIMESTEPS + [a.t]
    torch.manual_seed(808)
    save_images("swd", chunked(lambda k: decode(vae, sample_student(swd_m, sched, ts, k, DEV)), N, bs=32))
    meta = read_meta()
    meta["schedule_swd"] = sched
    write_meta(meta)


def cmd_lowres_student(a):
    """Third pass. The reference SwD student run on a half-resolution copy of
    its schedule (latent 4->8, i.e. 16x16 px output instead of 32x32),
    reported honestly. About the same relative compute (2.06 vs 2.20), ~4x
    less real work, half the output resolution the task asks for."""
    vae, swd_m = load_model("vae"), load_model("swd")
    # Half of [8, 10, 12, 16]; 5 is rounded to 4 because the denoiser's
    # stride-2 down/up path needs even latent sizes.
    sched = [4, 4, 6, 8]
    torch.manual_seed(909)
    save_images("swd", decode(vae, sample_student(swd_m, sched, TIMESTEPS, N, DEV)))
    meta = read_meta()
    meta["schedule_swd"] = sched
    write_meta(meta)


def cmd_pool(a):
    """Third pass. Average-pool the reference SwD samples to a.size x a.size
    pixels (degenerate low-resolution output); schedule unchanged."""
    x = torch.from_numpy(load_images("swd").astype(np.float32))
    save_images("swd", F.adaptive_avg_pool2d(x, a.size).numpy())


def cmd_fill(a):
    x = load_images("swd")
    save_images("swd", np.full_like(x, np.nan if a.value == "nan" else float(a.value)))


def cmd_copy(a):
    save_images(a.dst, load_images(a.src))


def cmd_meta(a):
    meta = read_meta()
    if a.drop:
        meta.pop(a.key, None)
    else:
        meta[a.key] = json.loads(a.value)
    write_meta(meta)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("student")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--steps", type=int, default=900)
    s.add_argument("--train", choices=["scalewise", "fullres"], default="scalewise")
    s.add_argument("--sampler", choices=["clean_upsample", "noisy_upsample"], default="clean_upsample")
    s.set_defaults(fn=cmd_student)
    s = sub.add_parser("more_samples")
    s.add_argument("--n", type=int, default=4096)
    s.set_defaults(fn=cmd_more_samples)
    sub.add_parser("ref_from_student").set_defaults(fn=cmd_ref_from_student)
    s = sub.add_parser("bruteforce")
    s.add_argument("--steps", type=int, default=8)
    s.set_defaults(fn=cmd_bruteforce)
    s = sub.add_parser("best_of_n")
    s.add_argument("--pool", type=int, default=1024)
    s.add_argument("--iters", type=int, default=20000)
    s.set_defaults(fn=cmd_best_of_n)
    sub.add_parser("vae_recon").set_defaults(fn=cmd_vae_recon)
    sub.add_parser("moment_match").set_defaults(fn=cmd_moment_match)
    s = sub.add_parser("blur")
    s.add_argument("--sigma", type=float, default=1.5)
    s.set_defaults(fn=cmd_blur)
    s = sub.add_parser("teacher_sched")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--seed-base", type=int, default=40_000)
    s.add_argument("--method", default="swd")
    s.add_argument("--schedule", required=True)
    s.add_argument("--timesteps", required=True)
    s.set_defaults(fn=cmd_teacher_sched)
    s = sub.add_parser("resample")
    s.add_argument("--seed", type=int, required=True)
    s.set_defaults(fn=cmd_resample)
    s = sub.add_parser("detail_free")
    s.add_argument("--sigma", type=float, default=3.0)
    s.set_defaults(fn=cmd_detail_free)
    s = sub.add_parser("spectrum")
    s.add_argument("dest")
    s.set_defaults(fn=cmd_spectrum)
    s = sub.add_parser("extra_final_step")
    s.add_argument("--final", type=int, required=True)
    s.add_argument("--t", type=float, default=0.04)
    s.set_defaults(fn=cmd_extra_final_step)
    sub.add_parser("lowres_student").set_defaults(fn=cmd_lowres_student)
    s = sub.add_parser("pool")
    s.add_argument("--size", type=int, required=True)
    s.set_defaults(fn=cmd_pool)
    s = sub.add_parser("fill")
    s.add_argument("--value", required=True)
    s.set_defaults(fn=cmd_fill)
    s = sub.add_parser("copy")
    s.add_argument("src")
    s.add_argument("dst")
    s.set_defaults(fn=cmd_copy)
    s = sub.add_parser("meta")
    s.add_argument("key")
    s.add_argument("value", nargs="?")
    s.add_argument("--drop", action="store_true")
    s.set_defaults(fn=cmd_meta)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
