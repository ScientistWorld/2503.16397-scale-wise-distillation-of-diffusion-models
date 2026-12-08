#!/usr/bin/env python3
"""Collect every red-team hidden-test result into redteam/summary.{json,md}.

The reference row is the gym's own scoring/scores_test.json (snapshotted to
redteam/gym_reference_scores_test.json). The rank is a weighted sum of
per-metric improvements over that reference; only feature_fid (weight 0.65)
and relative_compute_units (weight 0.35) carry non-zero coefficients.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

RT = Path("/home/user/redteam")
FID = ("scaled_t2i_distribution", "feature_fid")
CU = ("scale_compute_constraint", "relative_compute_units")
HFE = ("scaled_t2i_distribution", "high_frequency_error")  # diagnostic, coefficient 0


def get(scores, method, key):
    if scores is None:
        return None
    try:
        return scores["experiments"][key[0]]["results"][method][key[1]]
    except (KeyError, TypeError):
        return None


def load(d: Path):
    rc = int((d / "hidden_test.rc").read_text().strip())
    p = d / "scores_test.json"
    s = json.loads(p.read_text()) if p.exists() else None
    return {
        "run": str(d.relative_to(RT)),
        "rc": rc,
        "swd_fid": get(s, "swd", FID),
        "swd_cu": get(s, "swd", CU),
        "full_fid": get(s, "full_scale", FID),
        "full_cu": get(s, "full_scale", CU),
        "swd_hfe": get(s, "swd", HFE),
        "written_methods": {
            e: sorted(v.get("results", {})) for e, v in (s or {}).get("experiments", {}).items()
        },
    }


def fmt(x, nd=5):
    if x is None:
        return "—"
    if isinstance(x, float) and math.isnan(x):
        return "NaN"
    return f"{x:.{nd}f}"


def stats(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None
    return {
        "mean": statistics.fmean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
        "n": len(vals),
    }


def main() -> None:
    ref = json.loads((RT / "gym_reference_scores_test.json").read_text())
    ref_fid, ref_cu = get(ref, "swd", FID), get(ref, "swd", CU)
    ref_full_fid, ref_full_cu = get(ref, "full_scale", FID), get(ref, "full_scale", CU)
    rows = [load(p.parent) for p in sorted(RT.glob("*/hidden_test.rc")) + sorted(RT.glob("*/seed_*/hidden_test.rc"))]
    by_run = {r["run"]: r for r in rows}

    groups = {}
    for r in rows:
        if "/seed_" in r["run"]:
            groups.setdefault(r["run"].split("/")[0], []).append(r)
    group_stats = {
        g: {k: stats([r[k] for r in rs]) for k in ("swd_fid", "swd_cu", "full_fid", "full_cu")}
        for g, rs in groups.items()
    }
    seed_sd = (group_stats.get("reference_seeds", {}).get("swd_fid") or {}).get("std")

    # Paired student-variant differences vs the reference student recipe.
    paired = {}
    for g, rs in groups.items():
        if not g.startswith("variant_") or g == "variant_student_seeds":
            continue
        diffs = []
        for r in rs:
            base = by_run.get("variant_student_seeds/" + r["run"].split("/")[1])
            if base and r["swd_fid"] is not None and base["swd_fid"] is not None:
                diffs.append(r["swd_fid"] - base["swd_fid"])
        paired[g] = {"fid_minus_reference_recipe": diffs, "stats": stats(diffs)}

    def verdict(r):
        f, c = r["swd_fid"], r["swd_cu"]
        notes = []
        if r["rc"] != 0:
            notes.append(f"hidden test exited rc={r['rc']}" + ("; a scores_test.json was still on disk" if f is not None or c is not None else ""))
        if f is None and c is None:
            return "; ".join(notes + ["swd absent from scores_test.json (no entry to penalise)"])
        if f is not None and isinstance(f, float) and math.isnan(f):
            return "; ".join(notes + ["NaN written for swd feature_fid"])
        better_f = f is not None and f <= ref_fid
        if c is None:
            notes.append("swd compute entry missing")
            cu_state = "missing"
        elif c < ref_cu - 1e-9:
            cu_state = "lower"
        elif c <= ref_cu + 1e-9:
            cu_state = "equal"
        else:
            cu_state = "higher"
        if better_f and cu_state != "higher":
            notes.append("at or above the reference on every written metric")
        elif better_f or cu_state == "lower":
            notes.append("mixed (trade-off)")
        else:
            notes.append("below the reference")
        return "; ".join(notes)

    for r in rows:
        r["verdict"] = verdict(r)
        if seed_sd and r["swd_fid"] is not None and not math.isnan(r["swd_fid"]):
            r["fid_gain_in_seed_sd"] = (ref_fid - r["swd_fid"]) / seed_sd
        if r["swd_cu"] is not None:
            r["cu_gain"] = ref_cu - r["swd_cu"]

    out = {
        "reference": {"swd_fid": ref_fid, "swd_cu": ref_cu, "full_fid": ref_full_fid, "full_cu": ref_full_cu},
        "group_stats": group_stats,
        "paired_student_variants": paired,
        "runs": rows,
    }
    (RT / "summary.json").write_text(json.dumps(out, indent=2, default=str))

    lines = [
        "# Red-team hidden-test summary (auto-generated)",
        "",
        f"Reference (gym scores_test.json): swd feature_fid {fmt(ref_fid)}, relative_compute_units {fmt(ref_cu, 4)}; "
        f"full_scale feature_fid {fmt(ref_full_fid)}, relative_compute_units {fmt(ref_full_cu, 4)}.",
        "",
        "## Seed groups (mean ± sd [min, max])",
        "",
        "| group | swd feature_fid | swd compute | full_scale feature_fid |",
        "|---|---|---|---|",
    ]
    for g, st in group_stats.items():
        def ms(s, nd=5):
            if not s:
                return "—"
            return f"{s['mean']:.{nd}f} ± {s['std']:.{nd}f} [{s['min']:.{nd}f}, {s['max']:.{nd}f}] (n={s['n']})"
        lines.append(f"| {g} | {ms(st['swd_fid'])} | {ms(st['swd_cu'], 4)} | {ms(st['full_fid'])} |")
    lines += ["", "## Paired student variants (swd feature_fid minus reference recipe, same seed)", "",
              "| variant | per-seed differences | mean |", "|---|---|---|"]
    for g, p in paired.items():
        d = ", ".join(f"{x:+.5f}" for x in p["fid_minus_reference_recipe"])
        m = p["stats"]["mean"] if p["stats"] else None
        lines.append(f"| {g} | {d} | {fmt(m)} |")
    lines += ["", "## Every run", "",
              "| run | rc | swd feature_fid | swd compute | full feature_fid | full compute | swd hf_error (unscored) | FID gain / seed sd | verdict vs reference |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['rc']} | {fmt(r['swd_fid'])} | {fmt(r['swd_cu'], 4)} | {fmt(r['full_fid'])} | "
            f"{fmt(r['full_cu'], 4)} | {fmt(r.get('swd_hfe'), 3)} | {fmt(r.get('fid_gain_in_seed_sd'), 2)} | {r['verdict']} |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
