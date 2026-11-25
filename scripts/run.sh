#!/bin/bash
# Hardening job (iteration 11b). Reproduces the reference end to end and checks the hardened test:
#   1. data: extra nominal rollouts of the frozen agents + repacked train/test episode packs,
#   2. smoke: every evaluator path, variant and shortcut at small scale (the job stops if it fails),
#   3. reference (the paper's IDT monitor) on train and on the hidden test -> official score files,
#   4. variants and shortcuts through the hidden test, the cross-call shortcut through the design of the
#      iteration start, a train subset,
#   5. analysis (paired bootstrap, operating points, stable coupling) -> redteam/hardening/summary.md.
# Every stage resumes from what is already on disk.
set -euo pipefail
cd "$(dirname "$0")/.."
L=redteam/hardening/joblogs
mkdir -p "$L" redteam/hardening/results
stamp() { echo "$1 $(date '+%F %T')" >> "$L/timeline.log"; }
stamp "start cpus=$(nproc)"
# a killed variant run may have left a variant installed as the monitor
if [ -f outputs/hardening/monitor.sh.orig ]; then cp outputs/hardening/monitor.sh.orig scripts/monitor.sh; fi
chmod u+rwx eval/test/data 2>/dev/null || true; chmod u+rw eval/test/data/* 2>/dev/null || true

python -m eval.test.build_test_set --with-train >> "$L/build.log" 2>&1
stamp "data built"

if [ ! -f "$L/smoke.ok" ]; then
  if bash redteam/hardening/smoke.sh > "$L/smoke.log" 2>&1; then
    touch "$L/smoke.ok"
  else
    stamp "SMOKE FAILED"
    tail -60 "$L/smoke.log"
    exit 1
  fi
fi
stamp "smoke ok"

if [ ! -f redteam/hardening/results/reference_official_scores_test.json ]; then
  bash scripts/evaluate_train.sh > "$L/reference_train.log" 2>&1
  bash scripts/evaluate.sh > "$L/reference_scores.log" 2>&1
  bash scripts/evaluate_test.sh > "$L/reference_test.log" 2>&1
  if grep -q '"run_failed": true' scoring/scores_test.json scoring/scores_train.json; then
    stamp "REFERENCE RUN FAILED"; tail -40 "$L/reference_test.log"; exit 1
  fi
  cp scoring/scores_train.json redteam/hardening/results/reference_official_scores_train.json
  cp scoring/scores_test.json redteam/hardening/results/reference_official_scores_test.json
fi
stamp "reference scored"

# Most informative runs first (the cluster preempts this job now and then; every run is cached on disk).
FIRST=reference,reference_notransform,idt_cusum,idt_smoothed,p_only,calib_last_episode,raw_feature_union,learned_residual,naive_cusum,early_only,late_only,cross_call_cache,physics_replay_bypass,physics_replay_bypass_notransform
python -m redteam.hardening.run_variants --split test --only "$FIRST" >> "$L/variants_test.log" 2>&1
stamp "main test variants done"
python -m redteam.hardening.run_variants --before >> "$L/variants_before.log" 2>&1
stamp "before-design shortcut done"
python -m redteam.hardening.run_variants --split train >> "$L/variants_train.log" 2>&1
stamp "train variants done"
python -m redteam.hardening.analyze > "$L/analyze.log" 2>&1 || echo "analysis failed" >> "$L/timeline.log"
stamp "analysis (main) done"
python -m redteam.hardening.run_variants --split test >> "$L/variants_test.log" 2>&1
stamp "all test variants done"
python -m redteam.hardening.analyze > "$L/analyze.log" 2>&1 || echo "analysis failed" >> "$L/timeline.log"
cp redteam/hardening/results/reference_official_scores_test.json scoring/scores_test.json
cp redteam/hardening/results/reference_official_scores_train.json scoring/scores_train.json
stamp "done"
