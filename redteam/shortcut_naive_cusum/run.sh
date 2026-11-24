#!/bin/bash
# Shortcut (data-blind statistic): accumulate |z| of each IDT channel from the start of deployment without reset or drift term; the accumulated value grows with time, so the unchanged +/-3 sigma rule fires at a fixed time after onset on every stream.
# Puts the method in place as a future agent would (its results.json at the default
# artifact path), then runs the hidden test exactly as the harness does.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/shortcut_naive_cusum/impl.py > redteam/shortcut_naive_cusum/method.log 2>&1 || echo "impl failed: shortcut_naive_cusum"
bash redteam/common/hidden_test.sh redteam/shortcut_naive_cusum
