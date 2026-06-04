"""Full-resolution few-step baseline for the scaled benchmark.

The paper compares scale-wise schedules against counterparts that use the same
few-step distillation procedure at the final resolution for every step.  This
entrypoint trains only that constant-scale baseline and writes artifacts in the
same format consumed by eval/evaluate_outputs.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from method.swd import sample_student, sample_teacher, seed_all, train_student, train_teacher
from method.swd import train_vae


def main() -> None:
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--full-ckpt", default="checkpoints/full_scale.pt")
    parser.add_argument("--swd-ckpt", default="checkpoints/swd_unused.pt")
    parser.add_argument("--output-dir", default="checkpoints/outputs")
    args = parser.parse_args()

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = train_vae(args, device)
    teacher = train_teacher(args, device, vae)
    final_latent_size = args.size // args.vae_factor
    full_schedule = [final_latent_size, final_latent_size, final_latent_size, final_latent_size]
    timesteps = [0.80, 0.55, 0.32, 0.08]
    full = train_student(
        args,
        teacher,
        vae,
        device,
        full_schedule,
        timesteps,
        args.full_ckpt,
        "full",
        scale_wise=False,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    refs_latent = sample_teacher(teacher, args.eval_samples, args.teacher_sample_steps, final_latent_size, device)
    full_latent = sample_student(full, full_schedule, timesteps, args.eval_samples, device)
    refs = vae.decode(refs_latent).clamp(-1, 1)
    full_samples = vae.decode(full_latent).clamp(-1, 1)
    np.savez_compressed(out_dir / "teacher_reference.npz", images=refs.cpu().numpy())
    np.savez_compressed(
        out_dir / "full_scale.npz",
        images=full_samples.cpu().numpy(),
        compute_units=np.array([sum(s * s for s in full_schedule)]),
    )
    (out_dir / "metadata.json").write_text(
        json.dumps({"schedule_full": full_schedule, "timesteps": timesteps}, indent=2)
    )


if __name__ == "__main__":
    main()
