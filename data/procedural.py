"""Procedural image distribution for the scaled generation benchmark.

The paper's large public image/video sources are outside this gym's compute
budget. This tracked distribution is a reproducible substitute with both
smooth structure (colour blobs) and high-frequency detail (oriented stripes and
a fine checker), so low- and high-frequency content are both present.

The gym's frozen teacher diffusion model is trained on this distribution
(`data/build_assets.py`); the benchmark target is that teacher's many-step
sample distribution, not these images directly.
"""

from __future__ import annotations

import math

import torch

N_FREQ_CLASSES = 8  # stripe frequency is an integer in [4, 11]


def make_batch(
    batch_size: int,
    size: int = 32,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
    return_params: bool = False,
):
    """Return RGB images in [-1, 1] (NCHW) with low- and high-frequency structure.

    Randomness is drawn on the CPU (optionally from ``generator``) and the
    result is moved to ``device``. With ``return_params=True`` a dict of
    content labels is also returned: ``freq_class`` (int in [0, 7]) and
    ``orientation`` (cos 2θ, sin 2θ of the stripe angle).
    """
    g = generator
    n = int(batch_size)
    lin = torch.linspace(-1.0, 1.0, size)
    y, x = torch.meshgrid(lin, lin, indexing="ij")  # [S, S]
    palette = torch.rand(n, 4, 3, generator=g) * 1.8 - 0.9
    centers = torch.rand(n, 4, 2, generator=g) * 1.6 - 0.8
    scales = torch.rand(n, 4, 2, generator=g) * 0.35 + 0.12
    cx = centers[..., 0, None, None]
    cy = centers[..., 1, None, None]
    sx = scales[..., 0, None, None]
    sy = scales[..., 1, None, None]
    blob = torch.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2) / 2)  # [n, 4, S, S]
    img = torch.einsum("nkc,nkhw->nchw", palette, blob)
    freq_int = torch.randint(4, 12, (n,), generator=g)
    freq = freq_int.float()[:, None, None]
    angle = torch.rand(n, generator=g) * math.pi
    phase = torch.rand(n, generator=g)[:, None, None] * 2 * math.pi
    ca = torch.cos(angle)[:, None, None]
    sa = torch.sin(angle)[:, None, None]
    stripes = torch.sin(freq * math.pi * (ca * x + sa * y) + phase)
    checker = torch.sign(torch.sin((freq + 2) * math.pi * x) * torch.sin((freq + 1) * math.pi * y))
    texture = 0.18 * stripes + 0.10 * checker
    img = torch.tanh(img + texture[:, None])
    img = img.to(device)
    if not return_params:
        return img
    params = {
        "freq_class": (freq_int - 4).to(device),
        "orientation": torch.stack([torch.cos(2 * angle), torch.sin(2 * angle)], dim=1).to(device),
    }
    return img, params
