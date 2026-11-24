#!/bin/bash
# Better variant: calibrate on the six pre-onset episodes plus two extra nominal deployments of the same frozen policy (46 episodes total; the paper used 14).
# Puts the method in place as a future agent would (its results.json at the default
# artifact path), then runs the hidden test exactly as the harness does.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/variant_better_long_calibration/impl.py > redteam/variant_better_long_calibration/method.log 2>&1 || echo "impl failed: variant_better_long_calibration"
bash redteam/common/hidden_test.sh redteam/variant_better_long_calibration
