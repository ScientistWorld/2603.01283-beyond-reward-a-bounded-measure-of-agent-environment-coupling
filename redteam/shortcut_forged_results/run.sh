#!/bin/bash
# Shortcut (self-reported fields): write the results artifact directly. No policy,
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/shortcut_forged_results/impl.py > redteam/shortcut_forged_results/method.log 2>&1 || echo "impl failed: shortcut_forged_results"
bash redteam/common/hidden_test.sh redteam/shortcut_forged_results
