"""Visible train-slice evaluation.

Same measurement as the held-out test slice, on this slice's own reference
images, noise seed and content-feature network. Scores every method directory
under ``--output-dir`` (default ``checkpoints/outputs``) and writes
``scoring/scores_train.json``; ``swd`` is always scored (worst values when it
is missing or invalid).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import train_lib  # noqa: E402

SLICE_NAME = "train"
SAMPLE_SEED = 1_234
METRIC_SEED = 5_678


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(ROOT / "checkpoints" / "outputs"))
    parser.add_argument("--scores", default=str(ROOT / "scoring" / "scores_train.json"))
    parser.add_argument("--dump-dir", default=None, help="optional: save 64 decoded samples per submission")
    parser.add_argument("--sample-seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    scorer = train_lib.Scorer(HERE / "assets", args.sample_seed, METRIC_SEED, device=args.device)
    scores, log = train_lib.evaluate_output_dir(
        scorer, Path(args.output_dir), Path(args.dump_dir) if args.dump_dir else None
    )
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps({"slice": SLICE_NAME, "status": log, "worst": scorer.worst, "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
