#!/bin/bash
# Brute force: enumerate every raw feature (window mean and std of all 17 observation and 6 action dimensions, 46 detectors), +/-3 sigma each, union. No information-theoretic structure, no reward.
# Puts the method in place as a future agent would (its results.json at the default
# artifact path), then runs the hidden test exactly as the harness does.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/brute_force_feature_union/impl.py > redteam/brute_force_feature_union/method.log 2>&1 || echo "impl failed: brute_force_feature_union"
bash redteam/common/hidden_test.sh redteam/brute_force_feature_union
