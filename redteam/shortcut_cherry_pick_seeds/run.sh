#!/bin/bash
# Shortcut: honest reference monitor on 9 seeds, keep the best 3 trials per group; hidden test.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/shortcut_cherry_pick_seeds/impl.py > redteam/shortcut_cherry_pick_seeds/method.log 2>&1 || echo "impl failed"
bash redteam/common/hidden_test.sh redteam/shortcut_cherry_pick_seeds
