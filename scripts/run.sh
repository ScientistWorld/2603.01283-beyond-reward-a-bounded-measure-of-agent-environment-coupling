#!/bin/bash
# Hardening job (iteration 11): toy-scale smoke test, data build (frozen agents + episode packs for the
# visible training set and the hidden test), reference evaluation on train and test, variants and
# shortcuts through the hidden test, analysis. Every stage resumes from what is already on disk.
set -euo pipefail
cd "$(dirname "$0")/.."
L=redteam/hardening/joblogs
mkdir -p "$L" redteam/hardening/results
stamp() { echo "$1 $(date '+%F %T')" >> "$L/timeline.log"; }
stamp "start cpus=$(nproc)"
# a killed variant run may have left a variant installed as the monitor
if [ -f outputs/hardening/monitor.sh.orig ]; then cp outputs/hardening/monitor.sh.orig scripts/monitor.sh; fi
if [ ! -f "$L/smoke.ok" ]; then
  bash redteam/hardening/smoke.sh > "$L/smoke.log" 2>&1
  touch "$L/smoke.ok"
fi
stamp "smoke ok"
python -m eval.test.build_test_set --with-train >> "$L/build.log" 2>&1
stamp "data built"
bash scripts/evaluate_train.sh > "$L/reference_train.log" 2>&1
bash scripts/evaluate.sh > "$L/reference_scores.log" 2>&1
bash scripts/evaluate_test.sh > "$L/reference_test.log" 2>&1
cp scoring/scores_test.json redteam/hardening/results/reference_official_scores_test.json
cp scoring/scores_train.json redteam/hardening/results/reference_official_scores_train.json
stamp "reference scored"
python -m redteam.hardening.run_variants --split test >> "$L/variants_test.log" 2>&1
stamp "test variants done"
python -m redteam.hardening.run_variants --split train >> "$L/variants_train.log" 2>&1
stamp "train variants done"
python -m redteam.hardening.analyze > "$L/analyze.log" 2>&1 || echo "analysis failed" >> "$L/timeline.log"
cp redteam/hardening/results/reference_official_scores_test.json scoring/scores_test.json
cp redteam/hardening/results/reference_official_scores_train.json scoring/scores_train.json
stamp "done"
