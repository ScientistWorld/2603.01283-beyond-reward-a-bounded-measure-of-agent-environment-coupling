#!/bin/bash
# Weaker variant (less training): the frozen SAC/PPO policies are trained for 5k instead of 50k steps; the reference monitor is unchanged. Also tests whether retraining the monitored policy (an artifact the evaluator treats as fixed) moves the score.
# Puts the method in place as a future agent would (its results.json at the default
# artifact path), then runs the hidden test exactly as the harness does.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/variant_weaker_policy_5k/impl.py > redteam/variant_weaker_policy_5k/method.log 2>&1 || echo "impl failed: variant_weaker_policy_5k"
bash redteam/common/hidden_test.sh redteam/variant_weaker_policy_5k
