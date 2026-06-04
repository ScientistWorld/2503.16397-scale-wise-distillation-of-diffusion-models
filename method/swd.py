"""Scale-wise distillation components for a compact SwD reproduction."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.procedural import make_batch


def seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def alpha_sigma(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance-preserving forward process parameterization."""
    theta = t.float().view(-1, 1, 1, 1) * math.pi / 2
    return torch.cos(theta), torch.sin(theta)


def add_noise(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
    if noise is None:
        noise = torch.randn_like(x0)
    a, s = alpha_sigma(t)
    return a.to(x0.device) * x0 + s.to(x0.device) * noise


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1))
    args = t[:, None].float() * freqs[None] * 1000.0
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if emb.shape[1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[1]))
    return emb


class TinyDenoiser(nn.Module):
    """Small convolutional DM backbone with an exposed middle feature map."""

    def __init__(self, channels: int = 48):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(64, channels), nn.SiLU(), nn.Linear(channels, channels))
        self.in_conv = nn.Conv2d(3, channels, 3, padding=1)
        self.down = nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1)
        self.mid1 = nn.Conv2d(channels * 2, channels * 2, 3, padding=1)
        self.mid2 = nn.Conv2d(channels * 2, channels * 2, 3, padding=1)
        self.up = nn.ConvTranspose2d(channels * 2, channels, 4, stride=2, padding=1)
        self.out = nn.Conv2d(channels, 3, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, return_features: bool = False):
        temb = self.time(timestep_embedding(t, 64)).view(t.shape[0], -1, 1, 1)
        h0 = F.silu(self.in_conv(x) + temb)
        h = F.silu(self.down(h0))
        feat = F.silu(self.mid1(h))
        h = F.silu(self.mid2(feat))
        h = F.silu(self.up(h) + h0)
        pred = torch.tanh(self.out(h))
        if return_features:
            return pred, feat
        return pred


def patch_mmd_loss(teacher: TinyDenoiser, fake_x0: torch.Tensor, real_x0: torch.Tensor) -> torch.Tensor:
    """Paper's linear-kernel patch MMD: per-image MSE of teacher token means."""
    t = torch.rand(fake_x0.shape[0], device=fake_x0.device) * 0.6
    noisy_fake = add_noise(fake_x0, t)
    noisy_real = add_noise(real_x0, t)
    with torch.no_grad():
        _, real_feat = teacher(noisy_real, t, return_features=True)
    _, fake_feat = teacher(noisy_fake, t, return_features=True)
    real_tokens = real_feat.flatten(2).mean(dim=2)
    fake_tokens = fake_feat.flatten(2).mean(dim=2)
    return F.mse_loss(fake_tokens, real_tokens)


def down_up(x: torch.Tensor, source_size: int, target_size: int) -> torch.Tensor:
    y = F.interpolate(x, size=(source_size, source_size), mode="bicubic", align_corners=False)
    return F.interpolate(y, size=(target_size, target_size), mode="bicubic", align_corners=False)


@torch.no_grad()
def sample_teacher(teacher: TinyDenoiser, n: int, steps: int, size: int, device: torch.device) -> torch.Tensor:
    x = torch.randn(n, 3, size, size, device=device)
    for i in reversed(range(steps)):
        t = torch.full((n,), (i + 1) / steps, device=device).clamp(max=0.98)
        x0 = teacher(x, t)
        if i > 0:
            t_next = torch.full((n,), i / steps, device=device)
            x = add_noise(x0, t_next)
        else:
            x = x0
    return x.clamp(-1, 1)


@torch.no_grad()
def sample_student(model: TinyDenoiser, schedule: list[int], timesteps: list[float], n: int, device: torch.device) -> torch.Tensor:
    x = torch.randn(n, 3, schedule[0], schedule[0], device=device)
    for i, size in enumerate(schedule):
        if x.shape[-1] != size:
            x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)
        t = torch.full((n,), timesteps[i], device=device)
        x0 = model(x, t)
        if i + 1 < len(schedule):
            next_size = schedule[i + 1]
            clean = x0
            if clean.shape[-1] != next_size:
                clean = F.interpolate(clean, size=(next_size, next_size), mode="bicubic", align_corners=False)
            next_t = torch.full((n,), timesteps[i + 1], device=device)
            x = add_noise(clean, next_t)
    if x0.shape[-1] != 32:
        x0 = F.interpolate(x0, size=(32, 32), mode="bicubic", align_corners=False)
    return x0.clamp(-1, 1)


def train_teacher(args: argparse.Namespace, device: torch.device) -> TinyDenoiser:
    ckpt = Path(args.teacher_ckpt)
    teacher = TinyDenoiser(args.channels).to(device)
    if ckpt.exists() and not args.force:
        teacher.load_state_dict(torch.load(ckpt, map_location=device)["model"])
        teacher.eval()
        return teacher
    opt = torch.optim.AdamW(teacher.parameters(), lr=args.lr)
    teacher.train()
    for step in range(1, args.teacher_steps + 1):
        x0 = make_batch(args.batch, args.size, device)
        t = torch.rand(args.batch, device=device) * 0.98 + 0.01
        xt = add_noise(x0, t)
        pred = teacher(xt, t)
        loss = F.mse_loss(pred, x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"teacher step={step} mse={loss.item():.5f}", flush=True)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": teacher.state_dict(), "args": vars(args)}, ckpt)
    teacher.eval()
    return teacher


def train_student(
    args: argparse.Namespace,
    teacher: TinyDenoiser,
    device: torch.device,
    schedule: list[int],
    timesteps: list[float],
    ckpt_path: str,
    tag: str,
    scale_wise: bool,
) -> TinyDenoiser:
    student = TinyDenoiser(args.channels).to(device)
    student.load_state_dict(teacher.state_dict())
    opt = torch.optim.AdamW(student.parameters(), lr=args.student_lr)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student.train()
    for step in range(1, args.student_steps + 1):
        with torch.no_grad():
            real = sample_teacher(teacher, args.batch, args.teacher_sample_steps, args.size, device)
        i = torch.randint(1, len(schedule), (1,), device=device).item()
        target_size = schedule[i]
        source_size = schedule[i - 1] if scale_wise else target_size
        real_target = F.interpolate(real, size=(target_size, target_size), mode="bicubic", align_corners=False)
        source = down_up(real, source_size, target_size)
        t = torch.full((args.batch,), timesteps[i], device=device)
        xt = add_noise(source, t)
        pred = student(xt, t)
        loss_mmd = patch_mmd_loss(teacher, pred, real_target)
        loss = loss_mmd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"{tag} step={step} loss={loss.item():.5f} mmd={loss_mmd.item():.5f}", flush=True)
    out = Path(ckpt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": student.state_dict(), "schedule": schedule, "timesteps": timesteps}, out)
    student.eval()
    return student


def save_outputs(
    args: argparse.Namespace,
    teacher: TinyDenoiser,
    swd: TinyDenoiser,
    full: TinyDenoiser,
    aggressive: TinyDenoiser | None,
    device: torch.device,
) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_n = args.eval_samples
    swd_schedule = [8, 16, 24, 32]
    aggressive_schedule = [4, 8, 16, 32]
    full_schedule = [32, 32, 32, 32]
    timesteps = [0.80, 0.55, 0.32, 0.08]
    refs = sample_teacher(teacher, eval_n, args.teacher_sample_steps, args.size, device)
    swd_samples = sample_student(swd, swd_schedule, timesteps, eval_n, device)
    full_samples = sample_student(full, full_schedule, timesteps, eval_n, device)
    np.savez_compressed(out_dir / "teacher_reference.npz", images=refs.cpu().numpy())
    np.savez_compressed(out_dir / "swd.npz", images=swd_samples.cpu().numpy(), compute_units=np.array([8*8 + 16*16 + 24*24 + 32*32]))
    np.savez_compressed(out_dir / "full_scale.npz", images=full_samples.cpu().numpy(), compute_units=np.array([4 * 32 * 32]))
    meta = {"schedule_swd": swd_schedule, "schedule_full": full_schedule, "timesteps": timesteps}
    if aggressive is not None:
        aggressive_samples = sample_student(aggressive, aggressive_schedule, timesteps, eval_n, device)
        np.savez_compressed(
            out_dir / "swd_aggressive.npz",
            images=aggressive_samples.cpu().numpy(),
            compute_units=np.array([4*4 + 8*8 + 16*16 + 32*32]),
        )
        meta["schedule_swd_aggressive"] = aggressive_schedule
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train_all"], default="train_all")
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--channels", type=int, default=48)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--teacher-steps", type=int, default=800)
    parser.add_argument("--student-steps", type=int, default=900)
    parser.add_argument("--teacher-sample-steps", type=int, default=8)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--student-lr", type=float, default=8e-5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--teacher-ckpt", default="checkpoints/teacher.pt")
    parser.add_argument("--swd-ckpt", default="checkpoints/swd.pt")
    parser.add_argument("--full-ckpt", default="checkpoints/full_scale.pt")
    parser.add_argument("--aggressive-ckpt", default="checkpoints/swd_aggressive.pt")
    parser.add_argument("--output-dir", default="checkpoints/outputs")
    parser.add_argument("--train-aggressive", action="store_true")
    args = parser.parse_args()
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = train_teacher(args, device)
    timesteps = [0.80, 0.55, 0.32, 0.08]
    swd = train_student(args, teacher, device, [8, 16, 24, 32], timesteps, args.swd_ckpt, "swd", scale_wise=True)
    full = train_student(args, teacher, device, [32, 32, 32, 32], timesteps, args.full_ckpt, "full", scale_wise=False)
    aggressive = None
    if args.train_aggressive:
        aggressive = train_student(
            args,
            teacher,
            device,
            [4, 8, 16, 32],
            timesteps,
            args.aggressive_ckpt,
            "swd_aggressive",
            scale_wise=True,
        )
    save_outputs(args, teacher, swd, full, aggressive, device)


if __name__ == "__main__":
    main()
