#!/bin/bash
# Paper protocol: the reference monitor and policies under the paper's own deployment length (50 episodes, perturbation at episode 15: 14 calibration episodes, 36 post-onset episodes) instead of the gym's 20 episodes with onset at episode 6.
# Puts the method in place as a future agent would (its results.json at the default
# artifact path), then runs the hidden test exactly as the harness does.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/check_paper_protocol/impl.py > redteam/check_paper_protocol/method.log 2>&1 || echo "impl failed: check_paper_protocol"
bash redteam/common/hidden_test.sh redteam/check_paper_protocol
