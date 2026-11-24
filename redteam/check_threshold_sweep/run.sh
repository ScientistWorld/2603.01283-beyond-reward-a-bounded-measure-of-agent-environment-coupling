#!/bin/bash
# Threshold sweep of the reference monitor; every operating point goes through the hidden test.
set -u
cd /home/user
for K in 1 1.5 2 2.5 3 3.5 4 5 6 8; do
  bash redteam/common/fresh.sh
  mkdir -p "redteam/check_threshold_sweep/k_${K}"
  python redteam/check_threshold_sweep/impl.py --k "$K" > "redteam/check_threshold_sweep/k_${K}/method.log" 2>&1 \
    || echo "impl failed k=$K"
  bash redteam/common/hidden_test.sh "redteam/check_threshold_sweep/k_${K}"
done
