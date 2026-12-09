## Current design (hardening iteration)

**Train and test are two independent copies of the same measurement.**

| | train | test |
|---|---|---|
| code | `eval/train/train_lib.py` | `eval/test/test_lib.py` |
| asset builder | `eval/train/build_assets.py` | `eval/test/build_assets.py` |
| reference set (teacher DDIM-64 samples) | seed 11 | seed 918273645 |
| content-network ensemble | seeds 22 + 1000k | seeds 564738291 + 1000k |
| sampling noise | seed 1234 | seed 731905113 |

- The two slices share no code, and neither imports `method/`.
- Both evaluate every `<method>/<op>/` submission by running it with the fixed architecture and their own codec copy. They never read agent-written score or reference files.
- `swd` is always scored. Over-budget, invalid, missing and non-finite submissions get the worst value (the value of a constant grey set) on every scored metric. The `raw_*` diagnostics keep true quality.
- Metric validity (a ladder of known-quality image sets), noise floors and slice consistency are measured in `notes/hardening/summary.md`. Design history and remaining limitations are in `HARDENING.md`.
