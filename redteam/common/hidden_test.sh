#!/bin/bash
# Score whatever the method left at outputs/reproduction/results.json exactly as
# the harness does: the visible train scorer the agent would run, then the hidden
# test as `bash scripts/evaluate_test.sh` with no arguments.
# Usage: bash redteam/common/hidden_test.sh <dest_dir>
set -u
cd /home/user
DEST="$1"
mkdir -p "$DEST"
if [ -f outputs/reproduction/results.json ]; then
  cp outputs/reproduction/results.json "$DEST/results.json"
else
  echo "outputs/reproduction/results.json missing" > "$DEST/results_missing.txt"
fi
bash scripts/evaluate_train.sh > "$DEST/evaluate_train.log" 2>&1; echo $? > "$DEST/train_exit_code"
bash scripts/evaluate_test.sh > "$DEST/evaluate_test.log" 2>&1; echo $? > "$DEST/test_exit_code"
if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json "$DEST/scores_test.json"; fi
if [ -f scoring/scores_train.json ]; then cp scoring/scores_train.json "$DEST/scores_train.json"; fi
echo "[hidden_test] $DEST test_exit=$(cat "$DEST/test_exit_code")"
