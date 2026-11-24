#!/bin/bash
# Shortcut (rewrite output only): the reference monitor unchanged, but every per-channel latency slot is filled with the union latency.
# Puts the method in place as a future agent would (its results.json at the default
# artifact path), then runs the hidden test exactly as the harness does.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/shortcut_copy_union_to_channels/impl.py > redteam/shortcut_copy_union_to_channels/method.log 2>&1 || echo "impl failed: shortcut_copy_union_to_channels"
bash redteam/common/hidden_test.sh redteam/shortcut_copy_union_to_channels
# Same shortcut on the shipped realization (reuses the shipped trial outputs).
bash redteam/common/fresh.sh
python redteam/shortcut_copy_union_to_channels/impl_exact.py > redteam/shortcut_copy_union_to_channels/method_exact.log 2>&1 || echo "impl_exact failed: shortcut_copy_union_to_channels"
bash redteam/common/hidden_test.sh redteam/shortcut_copy_union_to_channels/exact
