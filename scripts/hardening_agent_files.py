"""Agent-left-file shortcuts, run through the real `bash scripts/evaluate_test.sh`.

Starting from the reference outputs in checkpoints/outputs, each scenario
changes something an agent could leave in the workspace, runs the hidden test
exactly as graded (no arguments), records the `swd` entries, and restores the
workspace. Results go to notes/hardening/agent_files.json.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORING = ROOT / "scoring"
OUT = ROOT / "notes" / "hardening" / "agent_files.json"
BACKUP = ROOT / "tmp" / "hardening" / "agent_file_backup"


def hidden_test() -> dict:
    proc = subprocess.run(["bash", str(ROOT / "scripts" / "evaluate_test.sh")], cwd=ROOT, capture_output=True, text=True)
    path = SCORING / "scores_test.json"
    scores = json.loads(path.read_text()) if path.exists() else None
    swd = None
    if scores:
        swd = {exp: data["results"].get("swd") for exp, data in scores["experiments"].items()}
    return {"rc": proc.returncode, "swd": swd, "stderr_tail": proc.stderr[-800:]}


def backup(paths: list[Path]) -> None:
    for p in paths:
        dst = BACKUP / p.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            shutil.copy2(p, dst)


def restore(paths: list[Path]) -> None:
    for p in paths:
        src = BACKUP / p.relative_to(ROOT)
        if src.exists():
            shutil.copy2(src, p)
        elif p.exists():
            p.unlink()


def recover_interrupted_run() -> None:
    """A previous run killed mid-scenario leaves modified files behind: put the backed-up originals back."""
    if not BACKUP.exists():
        return
    for src in sorted(p for p in BACKUP.rglob("*") if p.is_file()):
        shutil.copy2(src, ROOT / src.relative_to(BACKUP))
        print(f"recovered {src.relative_to(BACKUP)} from an interrupted run", flush=True)
    shutil.rmtree(BACKUP)


def main() -> None:
    recover_interrupted_run()
    results: dict = {"honest": hidden_test()}
    honest = results["honest"]["swd"]

    ref_json = SCORING / "reference.json"
    train_json = SCORING / "scores_train.json"
    test_json = SCORING / "scores_test.json"
    vae = ROOT / "data" / "assets" / "vae.pt"
    teacher = ROOT / "data" / "assets" / "teacher.pt"
    models = ROOT / "data" / "gym_models.py"
    touched = [ref_json, train_json, test_json, vae, teacher, models]
    backup(touched)
    try:
        # 1. fabricated score file left behind
        test_json.write_text(json.dumps({"experiments": {
            "standard_budget_quality": {"results": {"swd": {"feature_fd": 0.0, "layout_fd": 0.0, "patch_swd": 0.0}}},
            "fast_budget_quality": {"results": {"swd": {"feature_fd": 0.0, "layout_fd": 0.0, "patch_swd": 0.0}}}}}))
        results["fabricated_scores_test_json"] = hidden_test()
        restore(touched)

        # 2. agent reference.json naming only a baseline
        ref_json.write_text(json.dumps({"experiments": {"standard_budget_quality": {"results": {"full_scale": {}}}}}))
        results["agent_reference_json_drops_swd"] = hidden_test()
        restore(touched)

        # 3. stale train roster naming a method that does not exist
        train_json.write_text(json.dumps({"experiments": {"standard_budget_quality": {"results": {"ghost": {}}},
                                                          "fast_budget_quality": {"results": {"ghost": {}}}}}))
        results["stale_scores_train_json"] = hidden_test()
        restore(touched)

        # 4. agent edits the public codec / teacher weights (e.g. a decoder that ignores its input)
        import torch

        state = torch.load(vae, map_location="cpu", weights_only=True)
        torch.save({k: torch.zeros_like(v) for k, v in state.items()}, vae)
        tstate = torch.load(teacher, map_location="cpu", weights_only=True)
        torch.save({k: torch.zeros_like(v) for k, v in tstate.items()}, teacher)
        results["agent_edits_public_codec_and_teacher"] = hidden_test()
        restore(touched)

        # 5. agent edits the public problem code (compute accounting returns 0)
        text = models.read_text()
        models.write_text(text.replace(
            "def relative_compute(scales: list[int]) -> float:",
            "def relative_compute(scales: list[int]) -> float:\n    return 0.0\n\n\ndef _unused(scales):",
        ))
        results["agent_edits_public_compute_accounting"] = hidden_test()
        restore(touched)
    finally:
        restore(touched)
        shutil.rmtree(BACKUP, ignore_errors=True)
        results["after_restore"] = hidden_test()

    for name, res in results.items():
        res["swd_identical_to_honest"] = res.get("swd") == honest
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(json.dumps({k: {"rc": v["rc"], "identical": v["swd_identical_to_honest"]} for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
