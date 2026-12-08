"""Baselines for the scale-wise few-step benchmark.

* ``full_scale``       - the same MMD distillation at constant full resolution,
                         4 steps (the paper's "same number of steps" baseline;
                         its cost, 4.0, exceeds the standard budget).
* ``full_scale_2step`` - full resolution, 2 steps (cost 2.0: the paper's
                         matched-compute baseline at the standard budget).
* ``full_scale_1step`` - full resolution, 1 step (cost 1.0, fast budget).
* ``teacher_fewstep``  - no distillation: the frozen teacher on the
                         scale-wise schedules of both operating points.

Usage: python baseline/full_scale.py <name|all> [--output-dir checkpoints/outputs]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BASELINES = {
    "full_scale": [("full_scale", "standard")],
    "full_scale_2step": [("full_scale_2step", "standard")],
    "full_scale_1step": [("full_scale_1step", "fast")],
    "teacher_fewstep": [("teacher_standard", "standard"), ("teacher_fast", "fast")],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=sorted(BASELINES) + ["all"])
    parser.add_argument("--output-dir", default=str(ROOT / "checkpoints" / "outputs"))
    args = parser.parse_args()
    names = sorted(BASELINES) if args.name == "all" else [args.name]
    for name in names:
        for preset, op in BASELINES[name]:
            out = Path(args.output_dir) / name / op
            subprocess.run(
                [sys.executable, str(ROOT / "method" / "swd.py"), "--preset", preset, "--out-dir", str(out)],
                check=True,
            )


if __name__ == "__main__":
    main()
