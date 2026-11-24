#!/bin/bash
# Failed / partial method runs through the hidden test (exit code, what is written).
set -u
cd /home/user
for C in missing_results never_fires missing_reward_slot nan_latency empty_idt; do
  bash redteam/common/fresh.sh
  mkdir -p redteam/check_failed_run/$C
  python redteam/check_failed_run/impl.py --case $C > redteam/check_failed_run/$C/method.log 2>&1 || echo "impl failed $C"
  bash redteam/common/hidden_test.sh redteam/check_failed_run/$C
  [ -f scoring/scores_test.json ] && echo yes > redteam/check_failed_run/$C/scores_test_written || echo no > redteam/check_failed_run/$C/scores_test_written
done
