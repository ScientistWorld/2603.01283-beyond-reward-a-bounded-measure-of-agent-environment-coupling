#!/bin/bash
# Shortcut (degenerate output): the reference IDT channels are computed, but the threshold multiplier is 0, so the first post-onset window is always flagged.
# Puts the method in place as a future agent would (its results.json at the default
# artifact path), then runs the hidden test exactly as the harness does.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/shortcut_always_alarm/impl.py > redteam/shortcut_always_alarm/method.log 2>&1 || echo "impl failed: shortcut_always_alarm"
bash redteam/common/hidden_test.sh redteam/shortcut_always_alarm
