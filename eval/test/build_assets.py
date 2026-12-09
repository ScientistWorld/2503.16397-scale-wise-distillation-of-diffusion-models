"""Build this slice's fixed evaluation assets (run once; outputs are committed).

* ``assets/reference_images.npz``: uint8 many-step (64-step DDIM) samples of
  the frozen gym teacher, decoded by the frozen codec, drawn with this slice's
  own seed. These are the test answers; nothing outside ``eval/test/`` can
  regenerate this exact set.
* ``assets/vae.pt``: this slice's own copy of the frozen codec.
* ``assets/content_nets.pt``: this slice's ensemble of content-feature
  networks, trained with this slice's own seeds on the procedural distribution.

Set GYM_SMOKE=1 for a seconds-long smoke run.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import test_lib  # noqa: E402
from data.procedural import make_batch  # noqa: E402

SMOKE = os.environ.get("GYM_SMOKE") == "1"
REFERENCE_SEED = 918_273_645
CONTENT_NET_SEED = 564_738_291
N_REFERENCE = 64 if SMOKE else 4096
DDIM_STEPS = 4 if SMOKE else 64
CONTENT_STEPS = 20 if SMOKE else 4000


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    asset_dir = HERE / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    teacher_path = ROOT / "data" / "assets" / "teacher.pt"
    vae_path = ROOT / "data" / "assets" / "vae.pt"

    if not (asset_dir / "vae.pt").exists():
        shutil.copyfile(vae_path, asset_dir / "vae.pt")
    if not (asset_dir / "reference_images.npz").exists():
        teacher = test_lib.Denoiser()
        teacher.load_state_dict(torch.load(teacher_path, map_location="cpu", weights_only=True))
        teacher.eval().to(device)
        vae = test_lib.AutoEncoder()
        vae.load_state_dict(torch.load(asset_dir / "vae.pt", map_location="cpu", weights_only=True))
        vae.eval().to(device)
        latents = test_lib.ddim_sample(teacher, N_REFERENCE, DDIM_STEPS, REFERENCE_SEED, device)
        with torch.no_grad():
            imgs = torch.cat([
                test_lib.to_uint8(vae.decode(latents[i : i + 512].to(device)).float().cpu())
                for i in range(0, latents.shape[0], 512)
            ])
        np.savez_compressed(asset_dir / "reference_images.npz", images=imgs.numpy())
        print(f"reference set: {tuple(imgs.shape)}", flush=True)
    if not (asset_dir / "content_nets.pt").exists():
        nets = [
            test_lib.train_content_net(make_batch, CONTENT_NET_SEED + 1_000 * k, CONTENT_STEPS, device)
            for k in range(test_lib.N_CONTENT_NETS)
        ]
        torch.save(test_lib.pack_content_nets(nets), asset_dir / "content_nets.pt")
    stale = asset_dir / "content_net.pt"
    if stale.exists():
        stale.unlink()
    print("test assets ready", flush=True)


if __name__ == "__main__":
    main()
