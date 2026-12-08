"""Held-out test-slice evaluation.

Scores every method directory under ``--output-dir`` (default
``checkpoints/outputs``); the method ``swd`` is always scored and gets the
worst value of every scored metric when it is missing or invalid. Nothing the
method wrote besides ``generator.pt`` and ``schedule.json`` is read: no
agent-written reference, roster or score file is consulted.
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

import test_lib  # noqa: E402

SLICE_NAME = "test"
SAMPLE_SEED = 731_905_113
METRIC_SEED = 552_870_419


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(ROOT / "checkpoints" / "outputs"))
    parser.add_argument("--scores", default=str(ROOT / "scoring" / "scores_test.json"))
    parser.add_argument("--dump-dir", default=None, help="optional: save 64 decoded samples per submission")
    parser.add_argument("--sample-seed", type=int, default=SAMPLE_SEED, help="noise seed (only for noise studies)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    scorer = test_lib.Scorer(HERE / "assets", args.sample_seed, METRIC_SEED, device=args.device)
    scores, log = test_lib.evaluate_output_dir(
        scorer, Path(args.output_dir), Path(args.dump_dir) if args.dump_dir else None
    )
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps({"slice": SLICE_NAME, "status": log, "worst": scorer.worst, "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
