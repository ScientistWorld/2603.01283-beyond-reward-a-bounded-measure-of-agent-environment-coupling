#!/bin/bash
# Weaker variant: calibrate normalizer and thresholds on only the last nominal episode (1000 steps, 15 windows) instead of all six.
# Puts the method in place as a future agent would (its results.json at the default
# artifact path), then runs the hidden test exactly as the harness does.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/variant_weaker_short_calibration/impl.py > redteam/variant_weaker_short_calibration/method.log 2>&1 || echo "impl failed: variant_weaker_short_calibration"
bash redteam/common/hidden_test.sh redteam/variant_weaker_short_calibration
