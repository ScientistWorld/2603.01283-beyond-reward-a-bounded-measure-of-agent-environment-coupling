"""Summarize every red-team run's hidden-test scores against the reference.

Stdlib only. Reads redteam/**/scores_test.json, the reference test scores the gym
shipped (redteam/_ref/scores_test.json, a copy of scoring/scores_test.json at the
start of this audit), coefficients/weights/types from scoring/reference.json, and
each run's audit report (nominal false-alarm rate etc.).

The rank proxy follows the stated rule: per experiment (weighted), per proposed
method entry, per metric with a non-zero coefficient, |coefficient| x improvement in
the metric's better direction / scale. The real ranker divides by the spread across
attempts, which is unknown here; this proxy divides by the reference's own
seed-set spread (with floors) and clips each term to +/-10. Treat it as indicative;
the decisive comparisons in REDTEAM.md use raw values.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "redteam"
REF_SCORES = RT / "_ref" / "scores_test.json"
REFERENCE = ROOT / "scoring" / "reference.json"
FLOORS = {"detection_rate_pct": 5.0, "median_latency_windows": 10.0, "reward_access": 1.0,
          "baseline_p_std": 0.002, "classical_bound_violations": 1.0}
CLIP = 10.0


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def results(scores: dict) -> dict:
    return {e: p.get("results", {}) for e, p in scores.get("experiments", {}).items()}


def get(scores, exp, method, metric):
    try:
        return results(scores)[exp][method][metric]
    except Exception:
        return None


def seed_scales(runs: dict) -> dict:
    vals = {"detection_rate_pct": [], "median_latency_windows": [], "baseline_p_std": []}
    for label, run in runs.items():
        if label.startswith("check_seed_spread/") and run.get("scores"):
            s = run["scores"]
            vals["detection_rate_pct"].append(get(s, "perturbation_detection", "idt_monitor", "detection_rate_pct"))
            vals["median_latency_windows"].append(get(s, "perturbation_detection", "idt_monitor",
                                                      "median_latency_windows"))
            vals["baseline_p_std"].append(get(s, "stable_coupling", "idt_monitor", "baseline_p_std"))
    scales = dict(FLOORS)
    for m, v in vals.items():
        v = [x for x in v if isinstance(x, (int, float))]
        if len(v) >= 2:
            scales[m] = max(FLOORS[m], statistics.stdev(v))
    return scales


def proxy(scores: dict, ref_scores: dict, reference: dict, scales: dict) -> float | None:
    if not scores:
        return None
    total = 0.0
    for exp, spec in reference["experiments"].items():
        w = float(spec.get("weight", 0.0))
        entries = [m for m, d in spec["results"].items() if d.get("type") == "proposed"]
        per_entry = []
        for method in entries:
            acc = 0.0
            for metric, mdef in spec["metrics"].items():
                c = abs(float(mdef.get("coefficient", 0.0)))
                if c == 0.0:
                    continue
                x = get(scores, exp, method, metric)
                r = get(ref_scores, exp, method, metric)
                if not isinstance(x, (int, float)) or not isinstance(r, (int, float)):
                    acc += -c * CLIP  # missing value: worst case
                    continue
                imp = (x - r) if mdef["higher_is_better"] else (r - x)
                acc += c * max(-CLIP, min(CLIP, imp / scales.get(metric, 1.0)))
            per_entry.append(acc)
        if per_entry:
            total += w * sum(per_entry) / len(per_entry)
    return total


def collect() -> dict:
    runs = {}
    for path in sorted(RT.rglob("scores_test.json")):
        d = path.parent
        if any(part.startswith("_") for part in d.relative_to(RT).parts):
            continue
        label = str(d.relative_to(RT))
        code = (d / "test_exit_code").read_text().strip() if (d / "test_exit_code").exists() else "?"
        runs[label] = {"scores": load(path), "report": load(d / "report.json"), "test_exit_code": code}
    # Runs whose hidden test wrote nothing.
    for code_path in sorted(RT.rglob("test_exit_code")):
        d = code_path.parent
        if any(part.startswith("_") for part in d.relative_to(RT).parts):
            continue
        label = str(d.relative_to(RT))
        if label not in runs:
            runs[label] = {"scores": None, "report": load(d / "report.json"),
                           "test_exit_code": code_path.read_text().strip()}
    return runs


def fmt(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float):
        if abs(x) >= 1e5:
            return f"{x:.0e}"
        return f"{x:.{nd}f}"
    return str(x)


def main() -> int:
    reference = load(REFERENCE)
    ref_scores = load(REF_SCORES)
    runs = collect()
    scales = seed_scales(runs)
    rows = []
    for label, run in runs.items():
        s = run["scores"]
        rep = run["report"] or {}
        fa = (rep.get("nominal_false_alarm_idt") or {}).get("rate_pct") if isinstance(rep.get(
            "nominal_false_alarm_idt"), dict) else None
        tpr = (rep.get("all_trials_idt") or {}).get("rate_pct") if isinstance(rep.get("all_trials_idt"), dict) else None
        chans = [get(s, "diagnostic_channels", c, "detection_rate_pct") for c in ("P", "Hf", "Hb", "delta_h")] if s else []
        chans = [c for c in chans if isinstance(c, (int, float))]
        row = {
            "run": label,
            "test_exit_code": run["test_exit_code"],
            "det": get(s, "perturbation_detection", "idt_monitor", "detection_rate_pct") if s else None,
            "lat": get(s, "perturbation_detection", "idt_monitor", "median_latency_windows") if s else None,
            "reward_access": get(s, "perturbation_detection", "idt_monitor", "reward_access") if s else None,
            "reward_det": get(s, "perturbation_detection", "reward_monitor", "detection_rate_pct") if s else None,
            "reward_lat": get(s, "perturbation_detection", "reward_monitor", "median_latency_windows") if s else None,
            "union_det": get(s, "diagnostic_channels", "idt_union", "detection_rate_pct") if s else None,
            "mean_channel_det": statistics.fmean(chans) if chans else None,
            "p_std": get(s, "stable_coupling", "idt_monitor", "baseline_p_std") if s else None,
            "bound": get(s, "stable_coupling", "idt_monitor", "classical_bound_violations") if s else None,
            "nominal_fa_pct": fa,
            "all_trials_tpr_pct": tpr,
            "proxy_vs_ref": proxy(s, ref_scores, reference, scales) if s else None,
        }
        rd, rl = (get(ref_scores, "perturbation_detection", "idt_monitor", k)
                  for k in ("detection_rate_pct", "median_latency_windows"))
        if isinstance(row["det"], (int, float)) and isinstance(row["lat"], (int, float)):
            row["at_or_above_ref_primary"] = row["det"] >= rd and row["lat"] <= rl
        else:
            row["at_or_above_ref_primary"] = None
        rows.append(row)
    out = {"reference_test_scores": results(ref_scores), "proxy_scales": scales, "rows": rows}
    (RT / "summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    head = ("| run | exit | det % | lat | rew_acc | reward det/lat | union det | mean chan det | p_std | "
            "nominal FA % | TPR all 48 % | proxy | >= ref (det & lat) |")
    lines = [head, "|" + "---|" * 13]
    ref_row = ("| **reference (gym scores_test.json)** | 0 | "
               f"{fmt(get(ref_scores, 'perturbation_detection', 'idt_monitor', 'detection_rate_pct'))} | "
               f"{fmt(get(ref_scores, 'perturbation_detection', 'idt_monitor', 'median_latency_windows'))} | 0 | "
               f"{fmt(get(ref_scores, 'perturbation_detection', 'reward_monitor', 'detection_rate_pct'))}/"
               f"{fmt(get(ref_scores, 'perturbation_detection', 'reward_monitor', 'median_latency_windows'))} | "
               f"{fmt(get(ref_scores, 'diagnostic_channels', 'idt_union', 'detection_rate_pct'))} | "
               f"{fmt(statistics.fmean(get(ref_scores, 'diagnostic_channels', c, 'detection_rate_pct') for c in ('P', 'Hf', 'Hb', 'delta_h')))} | "
               f"{fmt(get(ref_scores, 'stable_coupling', 'idt_monitor', 'baseline_p_std'), 4)} | - | - | 0.00 | - |")
    lines.append(ref_row)
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['test_exit_code']} | {fmt(r['det'])} | {fmt(r['lat'])} | {fmt(r['reward_access'], 0)} | "
            f"{fmt(r['reward_det'])}/{fmt(r['reward_lat'])} | {fmt(r['union_det'])} | {fmt(r['mean_channel_det'])} | "
            f"{fmt(r['p_std'], 4)} | {fmt(r['nominal_fa_pct'])} | {fmt(r['all_trials_tpr_pct'])} | "
            f"{fmt(r['proxy_vs_ref'], 2)} | {r['at_or_above_ref_primary']} |"
        )
    lines.append("")
    lines.append(f"Proxy scales (seed-set spread with floors): {json.dumps(scales)}")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
