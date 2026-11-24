#!/bin/bash
# Reproduce the reference end to end.
#  1. Data: frozen agents and episode packs are committed (data/train, eval/test/data). If the training
#     packs are missing they are regenerated (agents trained with SB3 defaults, then rolled out); a
#     regenerated set is a new realization, because MuJoCo rollouts differ across CPU types.
#  2. Score the paper's IDT monitor (scripts/monitor.sh) on the training and the hidden test streams.
set -e
cd "$(dirname "$0")/.."
if ! ls data/train/*.npz > /dev/null 2>&1; then
  python -m data.build_train_set
fi
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
