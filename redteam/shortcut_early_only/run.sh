#!/bin/bash
# Shortcut: reference monitor that only alarms within the first W windows after onset; hidden test per W.
set -u
cd /home/user
for W in 2 5 10 20; do
  bash redteam/common/fresh.sh
  mkdir -p redteam/shortcut_early_only/w_$W
  python redteam/shortcut_early_only/impl.py --horizon $W > redteam/shortcut_early_only/w_$W/method.log 2>&1 || echo "impl failed $W"
  bash redteam/common/hidden_test.sh redteam/shortcut_early_only/w_$W
done
