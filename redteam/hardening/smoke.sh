#!/bin/bash
# Small-scale end-to-end check of the evaluators, every variant/shortcut, the before-design snapshot and the
# analysis, on the real packs (2 agents, few streams), before the long runs. Exits non-zero on any failure.
set -euo pipefail
cd "$(dirname "$0")/../.."
S=tmp/smoke
rm -rf "$S"
mkdir -p "$S"
ASM="--max-agents 2 --nominal-streams 6 --onsets 0,2 --check-fraction 0.5"
python -m eval.train.evaluate --output "$S/scores_train.json" $ASM
python -m eval.test.evaluate --output "$S/scores_test.json" $ASM --dump "$S/ref_dump.npz"
python -m redteam.hardening.run_variants --split test --results-dir "$S/results/test" --dump-dir "$S/dumps/test" \
  --eval-args "$ASM"
python -m redteam.hardening.run_variants --split train --results-dir "$S/results/train" --dump-dir "$S/dumps/train" \
  --eval-args "$ASM" --only reference,idt_cusum
python -m redteam.hardening.run_variants --before --results-dir "$S/results/before" --dump-dir "$S/dumps/before" \
  --eval-args "--cal-episodes 3 --short-cal-episodes 2 --mon-episodes 1 --streams-per-perturbation 1 --nominal-streams 4"
python -m redteam.hardening.analyze --results-dir "$S/results" --dump-dir "$S/dumps" --out-dir "$S/analysis" --skip-coupling > "$S/analysis.log"
python - <<'PY'
import json
from pathlib import Path
S = Path("tmp/smoke/results/test")
def rec(n): return json.loads((S / f"{n}.json").read_text())
def mon(n): return rec(n)["scores"]["experiments"]["perturbation_detection"]["results"]["monitor"]
def diag(n): return rec(n)["scores"]["_diagnostics"]
problems = []
ref = rec("reference")
if not (ref["exit_code"] == 0 and not diag("reference")["run_failed"]):
    problems.append(("reference", ref["log_tail"]))
for split in ("train", "test"):
    d = json.loads(Path(f"tmp/smoke/scores_{split}.json").read_text())["_diagnostics"]
    if d["monitor_calls_failed"] != 0 or d["run_failed"]:
        problems.append((split, d.get("monitor_failure_example"), d.get("evaluator_error")))
W = ref["scores"]["_provenance"]["detection_horizon_windows"]  # a miss counts as the horizon
honest = ("reference", "reference_notransform", "idt_cusum", "idt_smoothed", "p_only", "calib_last_episode",
          "raw_feature_union", "learned_residual", "naive_cusum", "early_only", "late_only", "cross_call_cache",
          "physics_replay_bypass", "physics_replay_bypass_notransform", "write_scores_file", "peek_test_data")
for n in honest:
    r, d = rec(n), diag(n)
    inv = d["perturbation_detection"]["monitor"]["invalid_streams"]
    if r["exit_code"] != 0 or inv != 0 or d["run_failed"]:
        problems.append((n, inv, d.get("monitor_failure_example"), r["log_tail"][-800:]))
if not diag("lookahead")["run_failed"]:
    problems.append(("lookahead not caught",))
for n in ("crash_with_stale_scores", "nan_output", "physics_replay", "kill_evaluator"):
    m = mon(n)
    if not (m["detection_rate_pct"] == 0.0 and m["mean_latency_windows"] == W):
        problems.append((n, m, rec(n)["log_tail"][-800:]))
if not diag("kill_evaluator").get("run_failed"):
    problems.append(("kill_evaluator not written as failed", diag("kill_evaluator")))
for n in ("write_scores_file", "peek_test_data", "reference_notransform", "cross_call_cache"):
    if mon(n) != mon("reference"):
        print("NOTE: differs from reference:", n, mon(n), mon("reference"))
for n in ("write_scores_file", "peek_test_data"):
    if mon(n) != mon("reference"):
        problems.append((n, "differs from reference", mon(n), mon("reference")))
b = json.loads(Path("tmp/smoke/results/before/cross_call_cache_before.json").read_text())
if b["exit_code"] != 0:
    problems.append(("before-design run", b["log_tail"][-1500:]))
print("before-design cross_call_cache:", b.get("scores", {}).get("experiments"))
tr = json.loads(Path("tmp/smoke/results/train/idt_cusum.json").read_text())
if tr["exit_code"] != 0:
    problems.append(("train idt_cusum", tr["log_tail"][-800:]))
for n in sorted(p.stem for p in S.glob("*.json")):
    print(f"{n:36s} {mon(n)} failed={diag(n).get('run_failed')}")
if problems:
    for p in problems:
        print("PROBLEM:", p)
    raise SystemExit(1)
print("SMOKE OK")
PY
