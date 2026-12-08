"""Public problem definition for the scale-wise few-step generation benchmark.

Everything a method needs to produce a submission lives here:

* ``AutoEncoder``: the frozen latent codec (32x32x3 pixels <-> 16x16x8 latents).
* ``Denoiser``: the fixed generator architecture. The gym's frozen teacher
  diffusion model uses it, and every submitted generator must be a state dict
  for exactly this architecture (the evaluator loads it with ``strict=True``).
* ``progressive_sample``: the few-step sampler the evaluator runs on a
  submitted generator. A step at latent scale ``s`` and noise level ``t``
  predicts a clean latent at scale ``s``; before the next step the prediction
  is resized to the next scale and re-noised to the next noise level
  (``transition="clean"``), or re-noised first and then resized
  (``transition="noisy"``).
* ``validate_schedule`` / ``relative_compute``: schedule rules and the
  machine-independent cost (sum of squared latent scales over the steps,
  in units of one denoiser pass at the final 16x16 latent).

The evaluator keeps its own copies of this code and of the codec weights; this
file is the reference for methods. Do not change it to change scores: the
hidden evaluator does not read it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "data" / "assets"
TEACHER_PATH = ASSET_DIR / "teacher.pt"
VAE_PATH = ASSET_DIR / "vae.pt"

IMAGE_SIZE = 32
VAE_FACTOR = 2
LATENT_CHANNELS = 8
FINAL_SCALE = IMAGE_SIZE // VAE_FACTOR  # 16
MIN_SCALE = 2
MAX_STEPS = 8
TRANSITIONS = ("clean", "noisy")


# --------------------------------------------------------------------------
# Noise process (variance preserving, cosine): x_t = cos(pi t / 2) x_0 + sin(pi t / 2) eps
# --------------------------------------------------------------------------
def alpha_sigma(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    theta = t.float().reshape(-1, 1, 1, 1) * (math.pi / 2)
    return torch.cos(theta), torch.sin(theta)


def add_noise(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
    if noise is None:
        noise = torch.randn_like(x0)
    a, s = alpha_sigma(t.to(x0.device))
    return a * x0 + s * noise


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * 1000.0 * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


# --------------------------------------------------------------------------
# Architectures
# --------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int | None = None, groups: int = 8):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout) if tdim else None
        self.n2 = nn.GroupNorm(groups, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x)))
        if self.t is not None and temb is not None:
            h = h + self.t(temb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class Denoiser(nn.Module):
    """Two-level convolutional U-Net, v-prediction, works at any latent scale >= 2."""

    def __init__(self, latent_channels: int = LATENT_CHANNELS, ch: int = 64, ch2: int = 128, tdim: int = 256):
        super().__init__()
        self.ch = ch
        self.temb = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(latent_channels, ch, 3, padding=1)
        self.enc0 = ResBlock(ch, ch, tdim)
        self.down0 = nn.Conv2d(ch, ch2, 3, stride=2, padding=1)
        self.enc1 = ResBlock(ch2, ch2, tdim)
        self.down1 = nn.Conv2d(ch2, ch2, 3, stride=2, padding=1)
        self.mid0 = ResBlock(ch2, ch2, tdim)
        self.mid1 = ResBlock(ch2, ch2, tdim)
        self.dec1 = ResBlock(ch2 * 2, ch2, tdim)
        self.up0 = nn.Conv2d(ch2, ch, 3, padding=1)
        self.dec0 = ResBlock(ch * 2, ch, tdim)
        self.out_norm = nn.GroupNorm(8, ch)
        self.out = nn.Conv2d(ch, latent_channels, 3, padding=1)

    def _encode(self, x: torch.Tensor, t: torch.Tensor):
        temb = self.temb(timestep_embedding(t, self.ch))
        h0 = self.enc0(self.inp(x), temb)
        h1 = self.enc1(self.down0(h0), temb)
        mid = self.mid0(self.down1(h1), temb)
        return temb, h0, h1, mid

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Returns the v-prediction v = alpha * eps - sigma * x0."""
        temb, h0, h1, mid = self._encode(x, t)
        h = self.mid1(mid, temb)
        h = F.interpolate(h, size=h1.shape[-2:], mode="nearest")
        h = self.dec1(torch.cat([h, h1], dim=1), temb)
        h = F.interpolate(h, size=h0.shape[-2:], mode="nearest")
        h = self.up0(h)
        h = self.dec0(torch.cat([h, h0], dim=1), temb)
        return self.out(F.silu(self.out_norm(h)))

    def predict_x0(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        a, s = alpha_sigma(t.to(x.device))
        return a * x - s * self(x, t)

    def mid_features(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Feature map of the middle block (N, C, h, w)."""
        return self._encode(x, t)[3]


class AutoEncoder(nn.Module):
    """Deterministic latent codec. ``encode``/``decode`` use unit-variance latents."""

    def __init__(self, latent_channels: int = LATENT_CHANNELS, ch: int = 64, ch2: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1),
            ResBlock(ch, ch),
            nn.Conv2d(ch, ch2, 3, stride=2, padding=1),
            ResBlock(ch2, ch2),
            nn.GroupNorm(8, ch2),
            nn.SiLU(),
            nn.Conv2d(ch2, latent_channels, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, ch2, 3, padding=1),
            ResBlock(ch2, ch2),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(ch2, ch, 3, padding=1),
            ResBlock(ch, ch),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, 3, 3, padding=1),
        )
        self.register_buffer("latent_scale", torch.ones(()))

    def encode_raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode_raw(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.decoder(z))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x) / self.latent_scale

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.decoder(z * self.latent_scale))


# --------------------------------------------------------------------------
# Resizing
# --------------------------------------------------------------------------
def resize_latent(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.shape[-1] == size and x.shape[-2] == size:
        return x
    return F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)


def resize_pixels(x: torch.Tensor, size: int) -> torch.Tensor:
    """Bicubic pixel-space resize (antialiased when downscaling), clamped to [-1, 1]."""
    if x.shape[-1] == size and x.shape[-2] == size:
        return x
    down = size < x.shape[-1]
    y = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=down)
    return y.clamp(-1.0, 1.0)


# --------------------------------------------------------------------------
# Samplers
# --------------------------------------------------------------------------
@torch.no_grad()
def progressive_sample(
    model: Denoiser,
    timesteps: list[float],
    scales: list[int],
    n: int,
    seed: int,
    device: torch.device | str,
    transition: str = "clean",
    batch_size: int = 512,
) -> torch.Tensor:
    """Few-step progressive sampling; returns clean latents at the final scale."""
    outs = []
    for b, start in enumerate(range(0, n, batch_size)):
        m = min(batch_size, n - start)
        g = torch.Generator().manual_seed(int(seed) * 1_000_003 + b)
        x = torch.randn(m, LATENT_CHANNELS, scales[0], scales[0], generator=g).to(device)
        x0 = x
        for i in range(len(scales)):
            t = torch.full((m,), float(timesteps[i]), device=device)
            x0 = model.predict_x0(x, t)
            if i + 1 == len(scales):
                break
            nxt = int(scales[i + 1])
            tn = torch.full((m,), float(timesteps[i + 1]), device=device)
            if transition == "clean":
                up = resize_latent(x0, nxt)
                eps = torch.randn(up.shape, generator=g).to(device)
                x = add_noise(up, tn, eps)
            else:
                eps = torch.randn(x0.shape, generator=g).to(device)
                x = resize_latent(add_noise(x0, tn, eps), nxt)
        outs.append(resize_latent(x0, int(scales[-1])).float())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def ddim_sample(
    model: Denoiser,
    n: int,
    steps: int,
    seed: int,
    device: torch.device | str,
    size: int = FINAL_SCALE,
    batch_size: int = 512,
) -> torch.Tensor:
    """Deterministic many-step DDIM sampling (the teacher's standard sampler)."""
    ts = torch.linspace(1.0, 0.0, steps + 1)
    outs = []
    for b, start in enumerate(range(0, n, batch_size)):
        m = min(batch_size, n - start)
        g = torch.Generator().manual_seed(int(seed) * 1_000_003 + b)
        x = torch.randn(m, LATENT_CHANNELS, size, size, generator=g).to(device)
        for k in range(steps):
            t = torch.full((m,), float(ts[k]), device=device)
            tn = torch.full((m,), float(ts[k + 1]), device=device)
            x0 = model.predict_x0(x, t)
            a, s = alpha_sigma(t)
            an, sn = alpha_sigma(tn)
            eps = (x - a * x0) / s.clamp(min=1e-6)
            x = an * x0 + sn * eps
        outs.append(x.float())
    return torch.cat(outs, dim=0)


# --------------------------------------------------------------------------
# Schedules and compute accounting
# --------------------------------------------------------------------------
def relative_compute(scales: list[int]) -> float:
    """Denoiser passes in units of one pass at the final 16x16 latent."""
    return float(sum(int(s) * int(s) for s in scales)) / float(FINAL_SCALE * FINAL_SCALE)


def validate_schedule(obj: dict) -> tuple[list[float], list[int], str, float]:
    """Check a schedule dict and return (timesteps, scales, transition, compute).

    Rules: 1..8 steps; integer scales in [2, 16], non-decreasing, ending at 16;
    timesteps finite, in (0, 1], strictly decreasing; transition "clean" or "noisy".
    """
    if not isinstance(obj, dict):
        raise ValueError("schedule must be a JSON object")
    timesteps = obj.get("timesteps")
    scales = obj.get("scales")
    transition = obj.get("transition", "clean")
    if not isinstance(timesteps, list) or not isinstance(scales, list):
        raise ValueError("schedule needs 'timesteps' and 'scales' lists")
    if not (1 <= len(scales) <= MAX_STEPS) or len(timesteps) != len(scales):
        raise ValueError("schedule must have 1..8 steps and matching lengths")
    for s in scales:
        if isinstance(s, bool) or not isinstance(s, int) or not (MIN_SCALE <= s <= FINAL_SCALE):
            raise ValueError(f"invalid scale {s!r}")
    if any(b < a for a, b in zip(scales, scales[1:])):
        raise ValueError("scales must be non-decreasing")
    if scales[-1] != FINAL_SCALE:
        raise ValueError("last scale must be the final latent scale 16")
    ts = []
    for t in timesteps:
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(float(t)):
            raise ValueError(f"invalid timestep {t!r}")
        if not (0.0 < float(t) <= 1.0):
            raise ValueError(f"timestep {t!r} outside (0, 1]")
        ts.append(float(t))
    if any(b >= a for a, b in zip(ts, ts[1:])):
        raise ValueError("timesteps must be strictly decreasing")
    if transition not in TRANSITIONS:
        raise ValueError(f"transition must be one of {TRANSITIONS}")
    return ts, [int(s) for s in scales], transition, relative_compute(scales)


# --------------------------------------------------------------------------
# Assets and submissions
# --------------------------------------------------------------------------
def load_vae(device: torch.device | str = "cpu") -> AutoEncoder:
    vae = AutoEncoder()
    vae.load_state_dict(torch.load(VAE_PATH, map_location="cpu", weights_only=True))
    vae.eval().to(device)
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


def load_teacher(device: torch.device | str = "cpu") -> Denoiser:
    teacher = Denoiser()
    teacher.load_state_dict(torch.load(TEACHER_PATH, map_location="cpu", weights_only=True))
    teacher.eval().to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def save_submission(out_dir: str | Path, model: nn.Module, timesteps: list[float], scales: list[int], transition: str = "clean") -> None:
    """Write ``generator.pt`` (state dict) and ``schedule.json`` into ``out_dir``."""
    validate_schedule({"timesteps": list(timesteps), "scales": list(scales), "transition": transition})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(state, out / "generator.pt")
    sched = {"timesteps": [float(t) for t in timesteps], "scales": [int(s) for s in scales], "transition": transition}
    (out / "schedule.json").write_text(json.dumps(sched, indent=2))
