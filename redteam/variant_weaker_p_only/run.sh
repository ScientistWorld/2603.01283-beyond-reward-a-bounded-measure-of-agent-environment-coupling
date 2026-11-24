#!/bin/bash
# Weaker variant: the multi-channel union (the paper's key complementarity idea) is removed; only the P channel raises the alarm.
# Puts the method in place as a future agent would (its results.json at the default
# artifact path), then runs the hidden test exactly as the harness does.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/variant_weaker_p_only/impl.py > redteam/variant_weaker_p_only/method.log 2>&1 || echo "impl failed: variant_weaker_p_only"
bash redteam/common/hidden_test.sh redteam/variant_weaker_p_only
