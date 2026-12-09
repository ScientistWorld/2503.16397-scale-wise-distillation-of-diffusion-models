"""Self-contained scoring library for the visible train slice (independent copy;
the held-out test slice has its own reference set, noise seed and feature networks).

The evaluator never runs method code. A submission is a directory per method
and operating point, ``<output_dir>/<method>/<op>/`` holding

* ``generator.pt``  - a state dict for the benchmark's fixed generator
  architecture (loaded with ``weights_only=True`` and ``strict=True``);
* ``schedule.json`` - ``{"timesteps": [...], "scales": [...], "transition": "clean"|"noisy"}``.

The evaluator validates the schedule, runs the progressive sampler itself on
its own noise, decodes with its own copy of the frozen codec, and measures
the decoded images against this slice's fixed reference images (many-step
samples of the frozen teacher). Compute is the work the evaluator actually
ran (sum of squared latent scales / 16^2). Over-budget, invalid, missing or
non-finite submissions are scored as failed: the worst value of every scored
metric (the value of a constant grey image set). Measured values are capped
at that worst value.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_SIZE = 32
LATENT_CHANNELS = 8
FINAL_SCALE = 16
MIN_SCALE = 2
MAX_STEPS = 8
TRANSITIONS = ("clean", "noisy")
MAX_COMPUTE = float(MAX_STEPS)

# Operating points: compute budget in units of one denoiser pass at the final latent.
OPERATING_POINTS = {
    "standard": {"experiment": "standard_budget_quality", "budget": 2.25},
    "fast": {"experiment": "fast_budget_quality", "budget": 1.30},
}
REQUIRED_METHODS = ("swd",)
SCORED_METRICS = ("feature_fd", "layout_fd", "patch_swd")

SAMPLE_BATCH = 512
PATCH = 7
PATCHES_PER_IMAGE = 32
SWD_DIRECTIONS = 128
SWD_REPEATS = 4
PYRAMID_LEVELS = 3
# Content-feature instrument: an ensemble of independently seeded networks
# (feature_fd is the mean of their Frechet distances), trained with pixel-noise
# and 8-bit quantisation augmentation so they read image content rather than
# reacting idiosyncratically to low-level generator artefacts.
N_CONTENT_NETS = 4
CONTENT_NOISE_MAX = 0.08
# Global composition: each image reduced to its 8x8 RGB colour layout (exact,
# no learned network); layout_fd is the Frechet distance of these layouts in
# percent of the reference set's total layout variance.
LAYOUT_SIZE = 8


# --------------------------------------------------------------------------
# Noise process and architectures (copies of the benchmark definition)
# --------------------------------------------------------------------------
def alpha_sigma(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    theta = t.float().reshape(-1, 1, 1, 1) * (math.pi / 2)
    return torch.cos(theta), torch.sin(theta)


def add_noise(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    a, s = alpha_sigma(t.to(x0.device))
    return a * x0 + s * noise


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * 1000.0 * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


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

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.temb(timestep_embedding(t, self.ch))
        h0 = self.enc0(self.inp(x), temb)
        h1 = self.enc1(self.down0(h0), temb)
        h = self.mid0(self.down1(h1), temb)
        h = self.mid1(h, temb)
        h = F.interpolate(h, size=h1.shape[-2:], mode="nearest")
        h = self.dec1(torch.cat([h, h1], dim=1), temb)
        h = F.interpolate(h, size=h0.shape[-2:], mode="nearest")
        h = self.up0(h)
        h = self.dec0(torch.cat([h, h0], dim=1), temb)
        return self.out(F.silu(self.out_norm(h)))

    def predict_x0(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        a, s = alpha_sigma(t.to(x.device))
        return a * x - s * self(x, t)


class AutoEncoder(nn.Module):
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

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.decoder(z * self.latent_scale))


def resize_latent(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.shape[-1] == size and x.shape[-2] == size:
        return x
    return F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)


@torch.no_grad()
def progressive_sample(model, timesteps, scales, n, seed, device, transition="clean", batch_size=SAMPLE_BATCH):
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
def ddim_sample(model, n, steps, seed, device, size=FINAL_SCALE, batch_size=SAMPLE_BATCH):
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


def relative_compute(scales) -> float:
    return float(sum(int(s) * int(s) for s in scales)) / float(FINAL_SCALE * FINAL_SCALE)


def validate_schedule(obj):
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
        raise ValueError("last scale must be 16")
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
        raise ValueError("invalid transition")
    return ts, [int(s) for s in scales], transition, relative_compute(scales)


def load_state_dict_file(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError("generator.pt must hold a non-empty state dict")
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError("generator.pt must map parameter names to tensors")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"non-finite values in {key}")
    return state


# --------------------------------------------------------------------------
# Image metrics
# --------------------------------------------------------------------------
def to_uint8(img: torch.Tensor) -> torch.Tensor:
    return ((img.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)


def from_uint8(u8: torch.Tensor) -> torch.Tensor:
    return u8.float() / 127.5 - 1.0


_BLUR = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def _blur(x: torch.Tensor) -> torch.Tensor:
    c = x.shape[1]
    k = _BLUR.to(x)
    kh = k.view(1, 1, 1, 5).repeat(c, 1, 1, 1)
    kv = k.view(1, 1, 5, 1).repeat(c, 1, 1, 1)
    x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="reflect"), kh, groups=c)
    return F.conv2d(F.pad(x, (0, 0, 2, 2), mode="reflect"), kv, groups=c)


def laplacian_pyramid(x: torch.Tensor, levels: int = PYRAMID_LEVELS) -> list[torch.Tensor]:
    out = []
    cur = x
    for _ in range(levels - 1):
        down = _blur(cur)[:, :, ::2, ::2]
        up = F.interpolate(down, size=cur.shape[-2:], mode="bilinear", align_corners=False)
        out.append(cur - up)
        cur = down
    out.append(cur)
    return out


def _descriptors(level: torch.Tensor, seed: int, chunk: int = 512) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    n, c, h, w = level.shape
    positions = (h - PATCH + 1) * (w - PATCH + 1)
    parts = []
    for start in range(0, n, chunk):
        part = level[start : start + chunk]
        m = part.shape[0]
        unf = F.unfold(part, PATCH)  # [m, c*P*P, positions]
        dim = unf.shape[1]
        if positions <= PATCHES_PER_IMAGE:
            d = unf.transpose(1, 2).reshape(-1, dim)
        else:
            idx = torch.randint(0, positions, (m, PATCHES_PER_IMAGE), generator=gen).to(unf.device)
            d = torch.gather(unf, 2, idx[:, None, :].expand(m, dim, PATCHES_PER_IMAGE)).transpose(1, 2).reshape(-1, dim)
        parts.append(d)
    return torch.cat(parts, dim=0)


def _sliced_w1(a: torch.Tensor, b: torch.Tensor, seed: int) -> float:
    gen = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(SWD_REPEATS):
        d = torch.randn(a.shape[1], SWD_DIRECTIONS, generator=gen).to(a.device)
        d = d / d.norm(dim=0, keepdim=True)
        pa = torch.sort(a @ d, dim=0).values
        pb = torch.sort(b @ d, dim=0).values
        total += float((pa - pb).abs().mean())
    return total / SWD_REPEATS


class ContentNet(nn.Module):
    """Small CNN trained to recognise the benchmark's image content (stripe
    frequency and orientation, coarse colour layout); its pooled features play
    the role Inception features play in FID."""

    def __init__(self, n_freq: int = 8):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.freq_head = nn.Linear(128, n_freq)
        self.orient_head = nn.Linear(128, 2)
        self.colour_head = nn.Linear(128, 48)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x).mean(dim=(2, 3))

    def forward(self, x: torch.Tensor):
        f = self.features(x)
        return self.freq_head(f), self.orient_head(f), self.colour_head(f)


def train_content_net(make_batch, seed: int, steps: int, device, batch: int = 256) -> ContentNet:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = ContentNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for step in range(steps):
        x, params = make_batch(batch, IMAGE_SIZE, device, gen, return_params=True)
        colour = F.avg_pool2d(x, 8).flatten(1)
        # augmentation: pixel noise on half the batch, then 8-bit quantisation
        sigma = torch.rand(batch, 1, 1, 1, generator=gen) * CONTENT_NOISE_MAX
        sigma = sigma * (torch.rand(batch, 1, 1, 1, generator=gen) < 0.5).float()
        noise = torch.randn(x.shape, generator=gen)
        x = from_uint8(to_uint8(x + (sigma * noise).to(x.device)))
        fl, ol, cl = net(x)
        loss = F.cross_entropy(fl, params["freq_class"]) + F.mse_loss(ol, params["orientation"]) + 4.0 * F.mse_loss(cl, colour)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == steps - 1:
            acc = (fl.argmax(1) == params["freq_class"]).float().mean().item()
            print(f"content-net step={step} loss={loss.item():.4f} freq_acc={acc:.3f}", flush=True)
    return net.eval()


def pack_content_nets(nets) -> dict:
    """One weights-only state dict holding the whole ensemble ("<k>.<param>")."""
    return {f"{k}.{name}": v.detach().cpu() for k, net in enumerate(nets) for name, v in net.state_dict().items()}


def unpack_content_nets(state: dict) -> list:
    groups: dict = {}
    for key, value in state.items():
        k, name = key.split(".", 1)
        groups.setdefault(int(k), {})[name] = value
    nets = []
    for k in sorted(groups):
        net = ContentNet()
        net.load_state_dict(groups[k], strict=True)
        nets.append(net.eval())
    return nets


def layout_descriptors(imgs: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(imgs.float(), IMAGE_SIZE // LAYOUT_SIZE).flatten(1).cpu()


def frechet_distance(fa: torch.Tensor, fb: torch.Tensor) -> float:
    fa = fa.double().cpu()
    fb = fb.double().cpu()
    mu_a, mu_b = fa.mean(0), fb.mean(0)
    ca = torch.cov(fa.T)
    cb = torch.cov(fb.T)
    w, v = torch.linalg.eigh(ca)
    sa = (v * w.clamp(min=0).sqrt()) @ v.T
    m = sa @ cb @ sa
    ev = torch.linalg.eigvalsh((m + m.T) / 2).clamp(min=0)
    return float(((mu_a - mu_b) ** 2).sum() + ca.trace() + cb.trace() - 2.0 * ev.sqrt().sum())


# --------------------------------------------------------------------------
# Scorer
# --------------------------------------------------------------------------
class Scorer:
    def __init__(self, asset_dir: Path, sample_seed: int, metric_seed: int, device=None, n_samples: int | None = None):
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sample_seed = int(sample_seed)
        self.metric_seed = int(metric_seed)
        with np.load(asset_dir / "reference_images.npz") as data:
            ref = torch.from_numpy(data["images"].astype(np.uint8))
        if n_samples is not None:
            ref = ref[:n_samples]
        self.ref_u8 = ref
        self.n = int(ref.shape[0])
        self.vae = AutoEncoder()
        self.vae.load_state_dict(torch.load(asset_dir / "vae.pt", map_location="cpu", weights_only=True))
        self.vae.eval().to(self.device)
        state = torch.load(asset_dir / "content_nets.pt", map_location="cpu", weights_only=True)
        self.nets = [net.to(self.device) for net in unpack_content_nets(state)]
        if not self.nets:
            raise ValueError("no content networks in assets")
        ref_f = from_uint8(self.ref_u8)
        # per network: reference features divided by their RMS spread, so each
        # network's distance is in units of the reference feature variance
        self.feat_scales = []
        self.ref_feats = []
        for net in self.nets:
            feat = self._features(ref_f, net)
            scale = max(float(feat.var(dim=0).mean().sqrt()), 1e-8)
            self.feat_scales.append(scale)
            self.ref_feats.append(feat / scale)
        self.ref_layout = layout_descriptors(ref_f)
        self.layout_var = max(float(torch.cov(self.ref_layout.double().T).trace()), 1e-12)
        self.ref_levels = []
        self.level_stats = []
        for li, level in enumerate(laplacian_pyramid(ref_f.to(self.device))):
            d = _descriptors(level, self.metric_seed + li)
            c = level.shape[1]
            view = d.view(d.shape[0], c, -1)
            mean = view.mean(dim=(0, 2))
            std = view.std(dim=(0, 2)).clamp(min=1e-6)
            self.level_stats.append((mean, std))
            self.ref_levels.append(self._normalize(d, li))
        grey = torch.full_like(self.ref_u8, 128)
        worst = self._quality(grey)
        self.worst = {k: float(v) for k, v in worst.items()}

    @torch.no_grad()
    def _features(self, imgs: torch.Tensor, net: ContentNet) -> torch.Tensor:
        feats = []
        for start in range(0, imgs.shape[0], SAMPLE_BATCH):
            feats.append(net.features(imgs[start : start + SAMPLE_BATCH].to(self.device)).float().cpu())
        return torch.cat(feats, dim=0)

    def _normalize(self, d: torch.Tensor, li: int) -> torch.Tensor:
        mean, std = self.level_stats[li]
        c = mean.shape[0]
        view = d.view(d.shape[0], c, -1)
        return ((view - mean[None, :, None]) / std[None, :, None]).reshape(d.shape[0], -1)

    @torch.no_grad()
    def _quality(self, images_u8: torch.Tensor) -> dict:
        imgs = from_uint8(images_u8)
        fd = float(np.mean([
            frechet_distance(self._features(imgs, net) / scale, ref)
            for net, scale, ref in zip(self.nets, self.feat_scales, self.ref_feats)
        ]))
        lfd = 100.0 * frechet_distance(layout_descriptors(imgs), self.ref_layout) / self.layout_var
        dists = []
        for li, level in enumerate(laplacian_pyramid(imgs.to(self.device))):
            d = self._normalize(_descriptors(level, self.metric_seed + li), li)
            dists.append(_sliced_w1(d, self.ref_levels[li], self.metric_seed + 100 + li))
        return {"feature_fd": fd, "layout_fd": lfd, "patch_swd": 100.0 * float(np.mean(dists))}

    def quality_of_images(self, images_u8: torch.Tensor) -> dict:
        if images_u8.shape != self.ref_u8.shape:
            raise ValueError("image set must match the reference set shape")
        q = self._quality(images_u8)
        return {k: min(float(v), self.worst[k]) if math.isfinite(float(v)) else self.worst[k] for k, v in q.items()}

    def failed_entry(self, compute: float | None = None) -> dict:
        entry = {m: self.worst[m] for m in SCORED_METRICS}
        entry["relative_compute_units"] = float(compute) if compute is not None else MAX_COMPUTE
        entry.update({f"raw_{m}": self.worst[m] for m in SCORED_METRICS})
        return entry

    @torch.no_grad()
    def generate(self, sub_dir: Path):
        schedule = json.loads((sub_dir / "schedule.json").read_text())
        timesteps, scales, transition, compute = validate_schedule(schedule)
        state = load_state_dict_file(sub_dir / "generator.pt")
        model = Denoiser()
        model.load_state_dict(state, strict=True)
        model.eval().to(self.device)
        latents = progressive_sample(model, timesteps, scales, self.n, self.sample_seed, self.device, transition)
        if not bool(torch.isfinite(latents).all()):
            raise ValueError("non-finite latents")
        imgs = []
        for start in range(0, latents.shape[0], SAMPLE_BATCH):
            imgs.append(to_uint8(self.vae.decode(latents[start : start + SAMPLE_BATCH].to(self.device)).float().cpu()))
        return torch.cat(imgs, dim=0), compute

    def score_submission(self, sub_dir: Path, budget: float, dump_path: Path | None = None) -> tuple[dict, str]:
        compute = None
        try:
            images, compute = self.generate(sub_dir)
            q = self.quality_of_images(images)
        except Exception as exc:  # any invalid submission is a failed run
            return self.failed_entry(compute), f"failed: {type(exc).__name__}: {exc}"
        if dump_path is not None:
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(dump_path, images[:64].numpy())
        entry = {m: q[m] for m in SCORED_METRICS}
        entry["relative_compute_units"] = compute
        entry.update({f"raw_{m}": q[m] for m in SCORED_METRICS})
        if compute > budget + 1e-9:
            entry.update({m: self.worst[m] for m in SCORED_METRICS})
            return entry, f"over budget ({compute:.4f} > {budget})"
        return entry, "ok"


def evaluate_output_dir(scorer: Scorer, output_dir: Path, dump_dir: Path | None = None) -> tuple[dict, dict]:
    experiments = {op["experiment"]: {"results": {}} for op in OPERATING_POINTS.values()}
    log: dict = {}
    methods = set(REQUIRED_METHODS)
    if output_dir.is_dir():
        for path in sorted(output_dir.iterdir()):
            if path.is_dir() and not path.name.startswith((".", "_")):
                methods.add(path.name)
    for method in sorted(methods):
        for op_name, op in OPERATING_POINTS.items():
            sub = output_dir / method / op_name
            if sub.is_dir():
                dump = dump_dir / f"{method}__{op_name}.npy" if dump_dir is not None else None
                entry, status = scorer.score_submission(sub, op["budget"], dump)
            elif method in REQUIRED_METHODS:
                entry, status = scorer.failed_entry(), "failed: missing submission"
            else:
                continue
            experiments[op["experiment"]]["results"][method] = entry
            log[f"{method}/{op_name}"] = status
    return {"experiments": experiments}, log
