"""Scale-wise Distillation (SwD) with the patch-level MMD objective.

Faithful small-scale implementation of the paper's MMD-only configuration
(the one the paper uses for SDXL and Wan2.1):

* Data: the frozen teacher's own many-step samples ("synthetic data generated
  by the teacher", 64-step DDIM), generated once and cached.
* Training step (Fig. 3): pick an adjacent scale pair [s_{i-1}, s_i] from the
  scale schedule; downscale the teacher images in pixel space to both scales
  and encode them with the codec; upsample the lower-scale latent to s_i and
  noise it to t_i; the student (initialised from the teacher) predicts the
  clean latent at s_i.
* Student (Appendix A): the teacher with trainable low-rank (LoRA) adapters on
  every convolution and linear layer; the adapters are merged into plain
  weights when the submission is written.
* Loss (Eq. 2): noise prediction and target with a shared t' ~ U(0, t'_max),
  t'_max = the SDXL interval "[0, 400]" mapped to this gym's process (0.548),
  extract the teacher's middle-block feature map, average the spatial tokens
  per image and take the squared distance of the means.
* Sampling (Fig. 2): the gym's progressive sampler - predict x0, upsample the
  clean prediction, re-noise to the next timestep.

Schedules follow the paper's SDXL setting (the paper's VP model distilled with
MMD only): scales [64, 80, 96, 128]/8 -> [8, 10, 12, 16] at the 16x16 latent,
timesteps t = [1000, 800, 600, 400] mapped to this gym's cosine VP process by
matching the signal-to-noise ratio -> [1.0, 0.877, 0.737, 0.548] (the first
step starts from pure noise).

Usage: python method/swd.py --preset swd_standard --out-dir checkpoints/outputs/swd/standard
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from data.gym_models import (
    Denoiser,
    add_noise,
    ddim_sample,
    load_teacher,
    load_vae,
    resize_latent,
    resize_pixels,
    save_submission,
    validate_schedule,
)

SMOKE = os.environ.get("GYM_SMOKE") == "1"
SYNTH_PATH = ROOT / "checkpoints" / "teacher_synth.npz"
SYNTH_N = 128 if SMOKE else 32768
SYNTH_STEPS = 4 if SMOKE else 64
SYNTH_SEED = 4242
CONFIG_PATH = ROOT / "method" / "reference_config.json"

SWD_TIMESTEPS = [1.0, 0.877, 0.737, 0.548]
SWD_SCALES = [8, 10, 12, 16]
MMD_TMAX = 0.548  # paper, SDXL: t' in [0, 400] -> SNR-matched gym time
LORA_RANK = 8  # paper: rank 64 on SDXL's 320-1280-channel layers; ~6-12% of this model's 64-128 channels
METHOD_VERSION = 2  # bump when the training procedure changes (invalidates cached study runs)


def reference_config() -> dict:
    """Reference hyperparameters (chosen on the visible train slice)."""
    cfg = {"lr": 1e-4, "steps": 3000, "batch": 64, "seed": 0, "fast_t2": 0.737, "two_step_t2": 0.737, "lora_rank": LORA_RANK}
    if CONFIG_PATH.exists():
        cfg.update(json.loads(CONFIG_PATH.read_text()))
    return cfg


def presets() -> dict:
    cfg = reference_config()
    fast_t = [1.0, cfg["fast_t2"]]
    two_t = [1.0, cfg["two_step_t2"]]
    return {
        # the paper's method at the two operating points
        "swd_standard": {"scales": SWD_SCALES, "timesteps": SWD_TIMESTEPS},
        "swd_fast": {"scales": [8, 16], "timesteps": fast_t},
        # same distillation at constant full resolution (the paper's full-scale baselines)
        "full_scale": {"scales": [16, 16, 16, 16], "timesteps": SWD_TIMESTEPS},
        "full_scale_2step": {"scales": [16, 16], "timesteps": two_t},
        "full_scale_1step": {"scales": [16], "timesteps": [1.0]},
        # no distillation: the teacher itself on the few-step schedules
        "teacher_standard": {"scales": SWD_SCALES, "timesteps": SWD_TIMESTEPS, "steps": 0},
        "teacher_fast": {"scales": [8, 16], "timesteps": fast_t, "steps": 0},
    }


@torch.no_grad()
def teacher_synthetic_data(teacher, vae, device) -> torch.Tensor:
    """uint8 [N, 3, 32, 32] teacher samples (64-step DDIM), cached on disk."""
    if SYNTH_PATH.exists():
        with np.load(SYNTH_PATH) as data:
            arr = data["images"]
        if arr.shape[0] >= SYNTH_N:
            return torch.from_numpy(arr[:SYNTH_N])
    t0 = time.time()
    lat = ddim_sample(teacher, SYNTH_N, SYNTH_STEPS, SYNTH_SEED, device)
    imgs = []
    for i in range(0, lat.shape[0], 512):
        x = vae.decode(lat[i : i + 512].to(device)).clamp(-1, 1)
        imgs.append(((x + 1) * 127.5).round().to(torch.uint8).cpu())
    imgs = torch.cat(imgs)
    SYNTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SYNTH_PATH, images=imgs.numpy())
    print(f"teacher synthetic data: {tuple(imgs.shape)} in {time.time() - t0:.0f}s", flush=True)
    return imgs


def _teacher_tokens(teacher: Denoiser, x: torch.Tensor, t: torch.Tensor, layers: str) -> list[torch.Tensor]:
    if layers == "mid":
        return [teacher.mid_features(x, t)]
    _, h0, h1, mid = teacher._encode(x, t)
    return [h0, h1, mid]


def patch_mmd_loss(teacher: Denoiser, fake: torch.Tensor, real: torch.Tensor, t_max: float = MMD_TMAX,
                   mode: str = "per_image", layers: str = "mid") -> torch.Tensor:
    """Linear-kernel MMD on the teacher's middle-block spatial tokens (Eq. 2).

    mode="per_image": squared distance of per-image token means (the paper's choice);
    mode="batch": token means over the whole batch (the paper's ablation B).
    t_max=0 extracts features from clean samples (the paper's ablation C).
    layers="multi" adds the teacher's two higher-resolution encoder blocks (not in the paper).
    """
    b = fake.shape[0]
    tt = torch.rand(b, device=fake.device) * t_max
    with torch.no_grad():
        real_feats = [f.mean(dim=(2, 3)) for f in _teacher_tokens(teacher, add_noise(real, tt), tt, layers)]
    fake_feats = [f.mean(dim=(2, 3)) for f in _teacher_tokens(teacher, add_noise(fake, tt), tt, layers)]
    loss = fake.new_zeros(())
    for ff, rf in zip(fake_feats, real_feats):
        if mode == "batch":
            loss = loss + ((ff.mean(0) - rf.mean(0)) ** 2).sum()
        else:
            loss = loss + ((ff - rf) ** 2).sum(dim=1).mean()
    return loss


class _LowRankDelta(nn.Module):
    """LoRA reparametrisation W -> W + B A; B starts at zero, so the student starts as the teacher."""

    def __init__(self, weight: torch.Tensor, rank: int, gen: torch.Generator):
        super().__init__()
        self.shape = tuple(weight.shape)
        fan_in = weight[0].numel()
        self.A = nn.Parameter(torch.randn(rank, fan_in, generator=gen) / math.sqrt(fan_in))
        self.B = nn.Parameter(torch.zeros(self.shape[0], rank))

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return w + (self.B @ self.A).view(self.shape)


def add_lora(model: nn.Module, rank: int, gen: torch.Generator) -> list[nn.Module]:
    """Freeze ``model`` and attach rank-``rank`` adapters to every conv / linear weight."""
    model.requires_grad_(False)
    mods = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    for m in mods:
        parametrize.register_parametrization(m, "weight", _LowRankDelta(m.weight.detach(), rank, gen))
    return mods


def merge_lora(mods: list[nn.Module]) -> None:
    for m in mods:
        parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)


def train_student(
    teacher: Denoiser,
    vae,
    synth_u8: torch.Tensor,
    timesteps: list[float],
    scales: list[int],
    *,
    steps: int,
    batch: int,
    lr: float,
    seed: int,
    device: torch.device,
    transition: str = "clean",
    pairing: str = "scalewise",
    mmd_tmax: float = MMD_TMAX,
    mmd_mode: str = "per_image",
    mmd_layers: str = "mid",
    lora_rank: int = LORA_RANK,
    log_every: int = 500,
) -> tuple[Denoiser, list[float]]:
    """lora_rank=0 fine-tunes all weights instead of training adapters."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    student = Denoiser()
    student.load_state_dict({k: v.detach().cpu() for k, v in teacher.state_dict().items()})
    losses: list[float] = []
    if steps <= 0:
        return student.to(device).eval(), losses
    lora_mods = add_lora(student, int(lora_rank), gen) if lora_rank and lora_rank > 0 else []
    student.to(device).train()
    opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=lr)
    synth = synth_u8.to(device)
    pair_steps = list(range(1, len(scales))) if len(scales) > 1 else [0]
    t0 = time.time()
    running = 0.0
    for step in range(steps):
        idx = torch.randint(0, synth.shape[0], (batch,), generator=gen).to(device)
        pix = synth[idx].float() / 127.5 - 1.0
        i = pair_steps[int(torch.randint(0, len(pair_steps), (1,), generator=gen))]
        s_tgt = int(scales[i])
        s_src = int(scales[i - 1]) if (i > 0 and pairing == "scalewise") else s_tgt
        with torch.no_grad():
            target = vae.encode(resize_pixels(pix, 2 * s_tgt))
            source = target if s_src == s_tgt else vae.encode(resize_pixels(pix, 2 * s_src))
            t = torch.full((batch,), float(timesteps[i]), device=device)
            if transition == "clean" or s_src == s_tgt:
                xt = add_noise(resize_latent(source, s_tgt), t)
            else:  # noise the low-resolution latent first, then upsample (the rejected strategy)
                xt = resize_latent(add_noise(source, t), s_tgt)
        pred = student.predict_x0(xt, t)
        loss = patch_mmd_loss(teacher, pred, target, mmd_tmax, mmd_mode, mmd_layers)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running += loss.item()
        if (step + 1) % log_every == 0 or step + 1 == steps:
            n = (step % log_every) + 1
            losses.append(running / n)
            print(f"  step={step + 1} mmd={running / n:.5f} ({time.time() - t0:.0f}s)", flush=True)
            running = 0.0
    merge_lora(lora_mods)
    return student.eval(), losses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="swd_standard", choices=sorted(presets()))
    parser.add_argument("--out-dir", required=True, help="submission dir, e.g. checkpoints/outputs/swd/standard")
    parser.add_argument("--scales", default=None, help="comma-separated latent scales (overrides preset)")
    parser.add_argument("--timesteps", default=None, help="comma-separated timesteps (overrides preset)")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--transition", default="clean", choices=["clean", "noisy"])
    parser.add_argument("--pairing", default="scalewise", choices=["scalewise", "samescale"])
    parser.add_argument("--mmd-tmax", type=float, default=MMD_TMAX)
    parser.add_argument("--mmd-mode", default="per_image", choices=["per_image", "batch"])
    parser.add_argument("--mmd-layers", default="mid", choices=["mid", "multi"])
    parser.add_argument("--lora-rank", type=int, default=None, help="0 = full fine-tuning")
    args = parser.parse_args()

    cfg = reference_config()
    preset = presets()[args.preset]
    scales = [int(s) for s in args.scales.split(",")] if args.scales else list(preset["scales"])
    timesteps = [float(t) for t in args.timesteps.split(",")] if args.timesteps else list(preset["timesteps"])
    steps = args.steps if args.steps is not None else preset.get("steps", cfg["steps"])
    batch = args.batch if args.batch is not None else cfg["batch"]
    lr = args.lr if args.lr is not None else cfg["lr"]
    seed = args.seed if args.seed is not None else cfg["seed"]
    lora_rank = args.lora_rank if args.lora_rank is not None else int(cfg["lora_rank"])
    if SMOKE:
        steps = min(steps, 6)
        batch = min(batch, 8)
    validate_schedule({"timesteps": timesteps, "scales": scales, "transition": args.transition})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = load_teacher(device)
    vae = load_vae(device)
    synth = teacher_synthetic_data(teacher, vae, device) if steps > 0 else torch.zeros(1, 3, 32, 32, dtype=torch.uint8)
    print(f"[swd] preset={args.preset} scales={scales} t={timesteps} steps={steps} lr={lr} seed={seed} "
          f"transition={args.transition} pairing={args.pairing} mmd_tmax={args.mmd_tmax} mmd_mode={args.mmd_mode} "
          f"mmd_layers={args.mmd_layers} lora_rank={lora_rank}", flush=True)
    student, losses = train_student(
        teacher, vae, synth, timesteps, scales,
        steps=steps, batch=batch, lr=lr, seed=seed, device=device,
        transition=args.transition, pairing=args.pairing, mmd_tmax=args.mmd_tmax, mmd_mode=args.mmd_mode,
        mmd_layers=args.mmd_layers, lora_rank=lora_rank,
    )
    save_submission(args.out_dir, student, timesteps, scales, args.transition)
    meta = {"preset": args.preset, "scales": scales, "timesteps": timesteps, "steps": steps, "batch": batch, "lr": lr,
            "seed": seed, "transition": args.transition, "pairing": args.pairing, "mmd_tmax": args.mmd_tmax,
            "mmd_mode": args.mmd_mode, "mmd_layers": args.mmd_layers, "lora_rank": lora_rank,
            "method_version": METHOD_VERSION, "loss_curve": losses}
    (Path(args.out_dir) / "train_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
