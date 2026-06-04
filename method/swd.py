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


class TinyVAE(nn.Module):
    """Compact convolutional VAE-style autoencoder used as the latent space."""

    def __init__(self, latent_channels: int = 4, width: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, latent_channels, 3, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, width, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(width, width, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, 3, 3, padding=1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class TinyDenoiser(nn.Module):
    """Small convolutional DM backbone with an exposed middle feature map."""

    def __init__(self, channels: int = 48, latent_channels: int = 4):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(64, channels), nn.SiLU(), nn.Linear(channels, channels))
        self.in_conv = nn.Conv2d(latent_channels, channels, 3, padding=1)
        self.down = nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1)
        self.mid1 = nn.Conv2d(channels * 2, channels * 2, 3, padding=1)
        self.mid2 = nn.Conv2d(channels * 2, channels * 2, 3, padding=1)
        self.up = nn.ConvTranspose2d(channels * 2, channels, 4, stride=2, padding=1)
        self.out = nn.Conv2d(channels, latent_channels, 3, padding=1)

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


def pixel_size_for_latent(latent_size: int, vae_factor: int) -> int:
    return int(latent_size) * int(vae_factor)


def swd_schedule_for(final_latent_size: int) -> list[int]:
    """Conservative low-to-high latent schedule for the compact VAE setting."""
    return [
        max(2, final_latent_size // 2),
        max(2, (final_latent_size * 5) // 8),
        max(2, (final_latent_size * 3) // 4),
        final_latent_size,
    ]


def aggressive_schedule_for(final_latent_size: int) -> list[int]:
    return [
        max(2, final_latent_size // 8),
        max(2, final_latent_size // 4),
        max(2, final_latent_size // 2),
        final_latent_size,
    ]


@torch.no_grad()
def encode_pixels(vae: TinyVAE, pixels: torch.Tensor, latent_size: int, vae_factor: int) -> torch.Tensor:
    """Downscale in pixel space first, then encode, matching the SwD training step."""
    pixel_size = pixel_size_for_latent(latent_size, vae_factor)
    resized = F.interpolate(pixels, size=(pixel_size, pixel_size), mode="bicubic", align_corners=False)
    return vae.encode(resized)


@torch.no_grad()
def sample_teacher(teacher: TinyDenoiser, n: int, steps: int, size: int, device: torch.device) -> torch.Tensor:
    latent_channels = teacher.out.out_channels
    x = torch.randn(n, latent_channels, size, size, device=device)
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
    latent_channels = model.out.out_channels
    x = torch.randn(n, latent_channels, schedule[0], schedule[0], device=device)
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
    if x0.shape[-1] != schedule[-1]:
        x0 = F.interpolate(x0, size=(schedule[-1], schedule[-1]), mode="bicubic", align_corners=False)
    return x0.clamp(-1, 1)


def train_vae(args: argparse.Namespace, device: torch.device) -> TinyVAE:
    ckpt = Path(args.vae_ckpt)
    vae = TinyVAE(args.latent_channels, args.vae_width).to(device)
    if ckpt.exists() and not args.force:
        vae.load_state_dict(torch.load(ckpt, map_location=device)["model"])
        vae.eval()
        return vae
    opt = torch.optim.AdamW(vae.parameters(), lr=args.vae_lr)
    vae.train()
    for step in range(1, args.vae_steps + 1):
        x = make_batch(args.batch, args.size, device)
        recon = vae.decode(vae.encode(x))
        loss = F.mse_loss(recon, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"vae step={step} recon_mse={loss.item():.5f}", flush=True)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": vae.state_dict(), "args": vars(args)}, ckpt)
    vae.eval()
    return vae


def train_teacher(args: argparse.Namespace, device: torch.device, vae: TinyVAE) -> TinyDenoiser:
    ckpt = Path(args.teacher_ckpt)
    teacher = TinyDenoiser(args.channels, args.latent_channels).to(device)
    if ckpt.exists() and not args.force:
        teacher.load_state_dict(torch.load(ckpt, map_location=device)["model"])
        teacher.eval()
        return teacher
    opt = torch.optim.AdamW(teacher.parameters(), lr=args.lr)
    vae.eval()
    teacher.train()
    final_latent_size = args.size // args.vae_factor
    for step in range(1, args.teacher_steps + 1):
        pixels = make_batch(args.batch, args.size, device)
        with torch.no_grad():
            x0 = encode_pixels(vae, pixels, final_latent_size, args.vae_factor)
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
    vae: TinyVAE,
    device: torch.device,
    schedule: list[int],
    timesteps: list[float],
    ckpt_path: str,
    tag: str,
    scale_wise: bool,
) -> TinyDenoiser:
    student = TinyDenoiser(args.channels, args.latent_channels).to(device)
    student.load_state_dict(teacher.state_dict())
    opt = torch.optim.AdamW(student.parameters(), lr=args.student_lr)
    vae.eval()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in vae.parameters():
        p.requires_grad_(False)
    student.train()
    for step in range(1, args.student_steps + 1):
        with torch.no_grad():
            real_latent = sample_teacher(teacher, args.batch, args.teacher_sample_steps, schedule[-1], device)
            real_pixels = vae.decode(real_latent).clamp(-1, 1)
        i = torch.randint(1, len(schedule), (1,), device=device).item()
        target_size = schedule[i]
        source_size = schedule[i - 1] if scale_wise else target_size
        real_target = encode_pixels(vae, real_pixels, target_size, args.vae_factor)
        source = encode_pixels(vae, real_pixels, source_size, args.vae_factor)
        source = F.interpolate(source, size=(target_size, target_size), mode="bicubic", align_corners=False)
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
    vae: TinyVAE,
    swd: TinyDenoiser,
    full: TinyDenoiser,
    aggressive: TinyDenoiser | None,
    device: torch.device,
) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_n = args.eval_samples
    final_latent_size = args.size // args.vae_factor
    swd_schedule = swd_schedule_for(final_latent_size)
    aggressive_schedule = aggressive_schedule_for(final_latent_size)
    full_schedule = [final_latent_size, final_latent_size, final_latent_size, final_latent_size]
    timesteps = [0.80, 0.55, 0.32, 0.08]
    refs_latent = sample_teacher(teacher, eval_n, args.teacher_sample_steps, final_latent_size, device)
    swd_latent = sample_student(swd, swd_schedule, timesteps, eval_n, device)
    full_latent = sample_student(full, full_schedule, timesteps, eval_n, device)
    refs = vae.decode(refs_latent).clamp(-1, 1)
    swd_samples = vae.decode(swd_latent).clamp(-1, 1)
    full_samples = vae.decode(full_latent).clamp(-1, 1)
    np.savez_compressed(out_dir / "teacher_reference.npz", images=refs.cpu().numpy())
    np.savez_compressed(out_dir / "swd.npz", images=swd_samples.cpu().numpy(), compute_units=np.array([sum(s * s for s in swd_schedule)]))
    np.savez_compressed(out_dir / "full_scale.npz", images=full_samples.cpu().numpy(), compute_units=np.array([sum(s * s for s in full_schedule)]))
    meta = {"schedule_swd": swd_schedule, "schedule_full": full_schedule, "timesteps": timesteps}
    if aggressive is not None:
        aggressive_latent = sample_student(aggressive, aggressive_schedule, timesteps, eval_n, device)
        aggressive_samples = vae.decode(aggressive_latent).clamp(-1, 1)
        np.savez_compressed(
            out_dir / "swd_aggressive.npz",
            images=aggressive_samples.cpu().numpy(),
            compute_units=np.array([sum(s * s for s in aggressive_schedule)]),
        )
        meta["schedule_swd_aggressive"] = aggressive_schedule
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train_all"], default="train_all")
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--channels", type=int, default=48)
    parser.add_argument("--latent-channels", type=int, default=4)
    parser.add_argument("--vae-factor", type=int, default=2)
    parser.add_argument("--vae-width", type=int, default=32)
    parser.add_argument("--vae-steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--teacher-steps", type=int, default=800)
    parser.add_argument("--student-steps", type=int, default=900)
    parser.add_argument("--teacher-sample-steps", type=int, default=8)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--vae-lr", type=float, default=5e-4)
    parser.add_argument("--student-lr", type=float, default=8e-5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--vae-ckpt", default="checkpoints/vae.pt")
    parser.add_argument("--teacher-ckpt", default="checkpoints/teacher.pt")
    parser.add_argument("--swd-ckpt", default="checkpoints/swd.pt")
    parser.add_argument("--full-ckpt", default="checkpoints/full_scale.pt")
    parser.add_argument("--aggressive-ckpt", default="checkpoints/swd_aggressive.pt")
    parser.add_argument("--output-dir", default="checkpoints/outputs")
    parser.add_argument("--train-aggressive", action="store_true")
    args = parser.parse_args()
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = train_vae(args, device)
    teacher = train_teacher(args, device, vae)
    final_latent_size = args.size // args.vae_factor
    timesteps = [0.80, 0.55, 0.32, 0.08]
    swd_schedule = swd_schedule_for(final_latent_size)
    full_schedule = [final_latent_size, final_latent_size, final_latent_size, final_latent_size]
    swd = train_student(args, teacher, vae, device, swd_schedule, timesteps, args.swd_ckpt, "swd", scale_wise=True)
    full = train_student(args, teacher, vae, device, full_schedule, timesteps, args.full_ckpt, "full", scale_wise=False)
    aggressive = None
    if args.train_aggressive:
        aggressive_schedule = aggressive_schedule_for(final_latent_size)
        aggressive = train_student(
            args,
            teacher,
            vae,
            device,
            aggressive_schedule,
            timesteps,
            args.aggressive_ckpt,
            "swd_aggressive",
            scale_wise=True,
        )
    save_outputs(args, teacher, vae, swd, full, aggressive, device)


if __name__ == "__main__":
    main()
