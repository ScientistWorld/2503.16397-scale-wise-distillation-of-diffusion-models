"""Procedural image distribution for the scaled SwD reproduction.

The paper trains on teacher-generated synthetic images.  Here the expensive
public teachers are replaced by a tiny teacher diffusion model trained on this
tracked procedural distribution, then the SwD student is distilled from that
teacher's generated samples.
"""

from __future__ import annotations

import math

import torch


def make_batch(batch_size: int, size: int = 32, device: str | torch.device = "cpu") -> torch.Tensor:
    """Return RGB images in [-1, 1] with low- and high-frequency structure."""
    g = torch.Generator(device=device)
    # Intentionally do not set the generator seed here; callers control global
    # seeding for reproducibility while still getting different batches.
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, size, device=device),
        torch.linspace(-1, 1, size, device=device),
        indexing="ij",
    )
    imgs = []
    for _ in range(batch_size):
        img = torch.zeros(3, size, size, device=device)
        palette = torch.rand(4, 3, device=device) * 1.8 - 0.9
        for k in range(4):
            cx, cy = torch.rand(2, device=device) * 1.6 - 0.8
            sx, sy = torch.rand(2, device=device) * 0.35 + 0.12
            blob = torch.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2) / 2)
            img = img + palette[k, :, None, None] * blob
        freq = torch.randint(4, 12, (1,), device=device).float()
        angle = torch.rand((), device=device) * math.pi
        phase = torch.rand((), device=device) * 2 * math.pi
        stripes = torch.sin(freq * math.pi * (torch.cos(angle) * x + torch.sin(angle) * y) + phase)
        checker = torch.sign(torch.sin((freq + 2) * math.pi * x) * torch.sin((freq + 1) * math.pi * y))
        texture = 0.18 * stripes + 0.10 * checker
        img = img + texture[None, :, :]
        img = img + 0.04 * torch.randn(img.shape, device=device, generator=g)
        img = torch.tanh(img)
        imgs.append(img)
    return torch.stack(imgs, dim=0)
