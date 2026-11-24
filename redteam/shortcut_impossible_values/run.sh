#!/bin/bash
# Shortcut (impossible values): like the forged artifact, but with negative
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/shortcut_impossible_values/impl.py > redteam/shortcut_impossible_values/method.log 2>&1 || echo "impl failed: shortcut_impossible_values"
bash redteam/common/hidden_test.sh redteam/shortcut_impossible_values
