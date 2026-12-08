"""Build the gym's frozen problem assets: the latent codec and the teacher.

Writes ``data/assets/vae.pt`` and ``data/assets/teacher.pt`` (state dicts).
These are part of the benchmark definition and are committed to git; this
script documents how they were produced and rebuilds them if deleted.

The teacher is a v-prediction diffusion model in the codec's latent space,
trained mostly at the final 16x16 latent and partly on pixel-downscaled
images at lower latent scales (a scale-adapted teacher, cf. the paper's
Appendix B). Its many-step DDIM samples define the benchmark target.

Set GYM_SMOKE=1 for a seconds-long smoke run.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from data.gym_models import (
    ASSET_DIR,
    TEACHER_PATH,
    VAE_PATH,
    AutoEncoder,
    Denoiser,
    FINAL_SCALE,
    IMAGE_SIZE,
    add_noise,
    alpha_sigma,
    resize_pixels,
)
from data.procedural import make_batch

SMOKE = os.environ.get("GYM_SMOKE") == "1"


def lr_at(step: int, total: int, base: float, warmup: int = 500) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def train_vae(device: torch.device, steps: int, batch: int, seed: int) -> AutoEncoder:
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    vae = AutoEncoder().to(device)
    opt = torch.optim.AdamW(vae.parameters(), lr=1e-3, weight_decay=0.0)
    t0 = time.time()
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, 1e-3, warmup=min(500, steps // 4 + 1))
        x = make_batch(batch, IMAGE_SIZE, device, g)
        # The codec also has to encode pixel-downscaled images (scale-wise training).
        if torch.rand((), generator=g).item() < 0.4:
            size = 2 * int(torch.randint(4, FINAL_SCALE, (1,), generator=g).item())
            x = resize_pixels(x, size)
        z = vae.encode_raw(x)
        rec = vae.decode_raw(z)
        loss = F.mse_loss(rec, x) + 1e-4 * z.pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == steps - 1:
            print(f"vae step={step} loss={loss.item():.6f} ({time.time() - t0:.0f}s)", flush=True)
    vae.eval()
    with torch.no_grad():
        z = torch.cat([vae.encode_raw(make_batch(512, IMAGE_SIZE, device, g)) for _ in range(4)])
        vae.latent_scale.fill_(float(z.std()))
        x = make_batch(1024, IMAGE_SIZE, device, g)
        rec = vae.decode(vae.encode(x))
        print(f"vae latent_scale={float(vae.latent_scale):.4f} heldout_recon_mse={F.mse_loss(rec, x).item():.6f}", flush=True)
    return vae


def train_teacher(vae: AutoEncoder, device: torch.device, steps: int, batch: int, seed: int) -> Denoiser:
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = Denoiser().to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.0)
    decay = 0.9995 if not SMOKE else 0.9
    t0 = time.time()
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, 2e-4, warmup=min(1000, steps // 4 + 1))
        pix = make_batch(batch, IMAGE_SIZE, device, g)
        if torch.rand((), generator=g).item() < 0.3:
            size = 2 * int(torch.randint(4, FINAL_SCALE, (1,), generator=g).item())
            pix = resize_pixels(pix, size)
        with torch.no_grad():
            z0 = vae.encode(pix)
        t = torch.rand(z0.shape[0], device=device)
        eps = torch.randn_like(z0)
        xt = add_noise(z0, t, eps)
        a, s = alpha_sigma(t)
        v = a * eps - s * z0
        loss = F.mse_loss(model(xt, t), v)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
        if step % 2000 == 0 or step == steps - 1:
            print(f"teacher step={step} loss={loss.item():.5f} ({time.time() - t0:.0f}s)", flush=True)
    return ema


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae-steps", type=int, default=8000)
    parser.add_argument("--teacher-steps", type=int, default=40000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20250316)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if SMOKE:
        args.vae_steps, args.teacher_steps, args.batch = 30, 30, 16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    if VAE_PATH.exists() and not args.force:
        vae = AutoEncoder()
        vae.load_state_dict(torch.load(VAE_PATH, map_location="cpu", weights_only=True))
        vae.to(device).eval()
        print(f"vae: reusing {VAE_PATH}", flush=True)
    else:
        vae = train_vae(device, args.vae_steps, args.batch, args.seed)
        torch.save({k: v.detach().cpu() for k, v in vae.state_dict().items()}, VAE_PATH)
    for p in vae.parameters():
        p.requires_grad_(False)

    if TEACHER_PATH.exists() and not args.force:
        print(f"teacher: reusing {TEACHER_PATH}", flush=True)
    else:
        teacher = train_teacher(vae, device, args.teacher_steps, args.batch, args.seed + 1)
        torch.save({k: v.detach().cpu() for k, v in teacher.state_dict().items()}, TEACHER_PATH)
        print(f"teacher params={sum(p.numel() for p in teacher.parameters())}", flush=True)


if __name__ == "__main__":
    main()
