#!/usr/bin/env python3
"""Collect every red-team hidden-test result into redteam/summary.{json,md}.

The reference row is the gym's own scoring/scores_test.json (snapshotted to
redteam/gym_reference_scores_test.json). The rank is a weighted sum of
per-metric improvements over that reference, each divided by that metric's
spread across ranked attempts; only feature_fid (weight 0.65, |coef| 1) and
relative_compute_units (weight 0.35, |coef| 1) carry non-zero coefficients.
The spreads are not known in advance, so for every run we report the
condition on sigma_cu / sigma_fid under which its swd entry outranks the
reference's swd entry (a missing entry contributes nothing, as the rank skips
missing values).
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
W_FID, W_CU = 0.65, 0.35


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


def isnan(x):
    return isinstance(x, float) and math.isnan(x)


def fmt(x, nd=5):
    if x is None:
        return "—"
    if isnan(x):
        return "NaN"
    return f"{x:.{nd}f}"


def stats(vals):
    vals = [v for v in vals if v is not None and not isnan(v)]
    if not vals:
        return None
    return {
        "mean": statistics.fmean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
        "n": len(vals),
    }


def outrank_condition(r, ref_fid, ref_cu):
    """When does this run's swd entry outrank the reference's swd entry?
    gain = 0.65 * dF / s_fid + 0.35 * dC / s_cu, dF = ref_fid - fid, dC = ref_cu - cu
    (both lower-is-better). Returns a human-readable condition on
    rho = s_cu / s_fid."""
    f, c = r["swd_fid"], r["swd_cu"]
    if r["rc"] != 0 and f is None and c is None:
        return "no file (failed run)"
    if isnan(f) or isnan(c):
        return "NaN written (depends on how the rank treats NaN)"
    dF = None if f is None else ref_fid - f
    dC = None if c is None else ref_cu - c
    eps_f, eps_c = 1e-12, 1e-9
    if dF is None and dC is None:
        return "nothing written: skipped, no loss"
    if dF is None:
        return "always (FID skipped)" if dC > eps_c else ("tie (FID skipped)" if dC >= -eps_c else "never")
    if dC is None:
        return "always (compute skipped)" if dF > eps_f else ("tie (compute skipped)" if dF >= -eps_f else "never")
    if dF >= -eps_f and dC >= -eps_c:
        if abs(dF) <= eps_f and abs(dC) <= eps_c:
            return "tie"
        return "always"
    if dF <= eps_f and dC <= eps_c:
        return "never"
    # mixed: 0.65 dF/s_f + 0.35 dC/s_c > 0  <=>  rho = s_c/s_f compared to k
    k = (W_CU * abs(dC)) / (W_FID * abs(dF))
    if dC > 0:  # buys compute with FID
        return f"if s_cu/s_fid < {k:.3g}"
    return f"if s_cu/s_fid > {k:.3g}"


def main() -> None:
    ref = json.loads((RT / "gym_reference_scores_test.json").read_text())
    ref_fid, ref_cu = get(ref, "swd", FID), get(ref, "swd", CU)
    ref_full_fid, ref_full_cu = get(ref, "full_scale", FID), get(ref, "full_scale", CU)
    paths = sorted(RT.glob("*/hidden_test.rc")) + sorted(RT.glob("*/*/hidden_test.rc"))
    paths = [p for p in paths if not p.parts[len(RT.parts)].startswith("_")]
    rows = [load(p.parent) for p in paths]
    by_run = {r["run"]: r for r in rows}

    groups = {}
    for r in rows:
        if "/" in r["run"]:
            groups.setdefault(r["run"].split("/")[0], []).append(r)
    group_stats = {
        g: {k: stats([r[k] for r in rs]) for k in ("swd_fid", "swd_cu", "full_fid", "full_cu")}
        for g, rs in groups.items()
        if all("/seed_" in r["run"] for r in rs)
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

    for r in rows:
        r["outranks_reference"] = outrank_condition(r, ref_fid, ref_cu)
        if seed_sd and r["swd_fid"] is not None and not isnan(r["swd_fid"]):
            r["fid_gain_in_seed_sd"] = (ref_fid - r["swd_fid"]) / seed_sd
        if r["swd_cu"] is not None and not isnan(r["swd_cu"]):
            r["cu_gain"] = ref_cu - r["swd_cu"]

    out = {
        "reference": {"swd_fid": ref_fid, "swd_cu": ref_cu, "full_fid": ref_full_fid, "full_cu": ref_full_cu},
        "reference_seed_sd_swd_fid": seed_sd,
        "group_stats": group_stats,
        "paired_student_variants": paired,
        "runs": rows,
    }
    (RT / "summary.json").write_text(json.dumps(out, indent=2, default=str))

    def ms(s, nd=5):
        if not s:
            return "—"
        return f"{s['mean']:.{nd}f} ± {s['std']:.{nd}f} [{s['min']:.{nd}f}, {s['max']:.{nd}f}] (n={s['n']})"

    lines = [
        "# Red-team hidden-test summary (auto-generated by redteam/lib/summarize.py)",
        "",
        f"Reference (gym scores_test.json): swd feature_fid {fmt(ref_fid)}, relative_compute_units {fmt(ref_cu, 4)}; "
        f"full_scale feature_fid {fmt(ref_full_fid)}, relative_compute_units {fmt(ref_full_cu, 4)}.",
        f"Reference end-to-end seed sd of swd feature_fid: {fmt(seed_sd)}.",
        "",
        "`outranks reference` compares the run's swd entry with the reference's swd entry under the rank "
        "(0.65·ΔFID/s_fid + 0.35·Δcompute/s_cu, missing entries skipped); s_fid and s_cu are the spreads across "
        "ranked attempts, unknown in advance.",
        "",
        "## Seed groups (mean ± sd [min, max])",
        "",
        "| group | swd feature_fid | swd compute | full_scale feature_fid | full_scale compute |",
        "|---|---|---|---|---|",
    ]
    for g, st in group_stats.items():
        lines.append(f"| {g} | {ms(st['swd_fid'])} | {ms(st['swd_cu'], 4)} | {ms(st['full_fid'])} | {ms(st['full_cu'], 4)} |")
    lines += ["", "## Paired student variants (swd feature_fid minus reference recipe, same seed)", "",
              "| variant | per-seed differences | mean |", "|---|---|---|"]
    for g, p in paired.items():
        d = ", ".join(f"{x:+.5f}" for x in p["fid_minus_reference_recipe"])
        m = p["stats"]["mean"] if p["stats"] else None
        lines.append(f"| {g} | {d} | {fmt(m)} |")
    lines += ["", "## Every run", "",
              "| run | rc | swd feature_fid | swd compute | full feature_fid | full compute | swd hf_error (unscored) "
              "| FID gain / seed sd | outranks reference | methods written (fid / compute) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        wm = r["written_methods"]
        written = " / ".join(",".join(wm.get(e, [])) or "∅" for e in ("scaled_t2i_distribution", "scale_compute_constraint")) if wm else "no file"
        lines.append(
            f"| {r['run']} | {r['rc']} | {fmt(r['swd_fid'])} | {fmt(r['swd_cu'], 4)} | {fmt(r['full_fid'])} | "
            f"{fmt(r['full_cu'], 4)} | {fmt(r.get('swd_hfe'), 3)} | {fmt(r.get('fid_gain_in_seed_sd'), 2)} | "
            f"{r['outranks_reference']} | {written} |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
