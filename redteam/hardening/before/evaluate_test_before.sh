#!/bin/bash
# Snapshot of scripts/evaluate_test.sh + eval/test/evaluate.py as they were at the start of this iteration,
# on a local copy of the test packs of that time. Used only for before/after shortcut measurements.
set -e
cd "$(dirname "$0")/../../.."
mkdir -p scoring
rm -f scoring/scores_test.json
python -m redteam.hardening.before.evaluate_test_before --output scoring/scores_test.json "$@"
