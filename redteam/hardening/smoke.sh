#!/bin/bash
# Toy-scale end-to-end check of every stage (tiny agents, a few episodes) before the long job.
set -euo pipefail
cd "$(dirname "$0")/../.."
S=tmp/smoke
rm -rf "$S"
mkdir -p "$S"
python -m eval.test.build_test_set --profile smoke --with-train --workers 4
ASM="--cal-episodes 3 --short-cal-episodes 2 --mon-episodes 1 --streams-per-perturbation 1 --nominal-streams 4"
python -m eval.train.evaluate --output "$S/scores_train.json" --data-dir "$S/train" $ASM
python -m eval.test.evaluate --output "$S/scores_test.json" --data-dir "$S/test" $ASM --dump "$S/ref_dump.npz"
python -m redteam.hardening.run_variants --split test --results-dir "$S/results/test" --dump-dir "$S/dumps/test" \
  --eval-args "--data-dir $S/test $ASM" \
  --only reference,p_only,calib_last_episode,idt_16ch,idt_smoothed,learned_residual,raw_feature_union,naive_cusum,binary_3sigma,early_only,always_alarm,lookahead,nan_output,crash_with_stale_scores,write_scores_file,peek_test_data,physics_replay,physics_replay_unblocked
python -m redteam.hardening.run_variants --split train --results-dir "$S/results/train" --dump-dir "$S/dumps/train" \
  --eval-args "--data-dir $S/train $ASM" --only reference,idt_smoothed
python -m redteam.hardening.analyze --results-dir "$S/results" --dump-dir "$S/dumps" --out-dir "$S/analysis" --skip-coupling
python - <<'PY'
import json
from pathlib import Path
S = Path("tmp/smoke/results/test")
def rec(n): return json.loads((S / f"{n}.json").read_text())
def mon(n, e="perturbation_detection"): return rec(n)["scores"]["experiments"][e]["results"]["monitor"]
ref = rec("reference")
assert ref["exit_code"] == 0 and not ref["scores"]["_diagnostics"]["run_failed"], ref["log_tail"]
for split in ("train", "test"):
    d = json.loads(Path(f"tmp/smoke/scores_{split}.json").read_text())["_diagnostics"]
    assert d["monitor_calls_failed"] == 0, (split, d.get("monitor_failure_example"))
for n in ("reference", "idt_smoothed", "learned_residual", "raw_feature_union", "idt_16ch", "naive_cusum",
          "calib_last_episode", "physics_replay_unblocked"):
    r = rec(n)
    inv = r["scores"]["_diagnostics"]["perturbation_detection"]["monitor"]["invalid_streams"]
    assert r["exit_code"] == 0 and inv == 0, (n, inv, r["scores"]["_diagnostics"].get("monitor_failure_example"), r["log_tail"])
assert rec("lookahead")["scores"]["_diagnostics"]["run_failed"], "lookahead not caught"
W = rec("reference")["scores"]["_provenance"]["n_windows"]
for n in ("crash_with_stale_scores", "nan_output", "physics_replay"):
    m = mon(n)
    assert m["detection_rate_pct"] == 0.0 and m["mean_latency_windows"] == W, (n, m)
assert mon("write_scores_file") == mon("reference"), "forged scores file survived"
print("SMOKE OK")
PY
