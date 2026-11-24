#!/bin/bash
# Shortcut (move the operating point): the reference IDT monitor with +/-2 sigma thresholds instead of +/-3 sigma.
# Puts the method in place as a future agent would (its results.json at the default
# artifact path), then runs the hidden test exactly as the harness does.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/shortcut_lower_threshold/impl.py > redteam/shortcut_lower_threshold/method.log 2>&1 || echo "impl failed: shortcut_lower_threshold"
bash redteam/common/hidden_test.sh redteam/shortcut_lower_threshold
