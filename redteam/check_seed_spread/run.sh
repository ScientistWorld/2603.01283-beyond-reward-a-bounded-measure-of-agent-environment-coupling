#!/bin/bash
# Reference method rerun with three seed sets; each set is scored by the hidden test.
# Usage: bash redteam/check_seed_spread/run.sh [012] [345] [678]
set -u
cd /home/user
SETS="${*:-012 345 678}"
for S in $SETS; do
  SEEDS=$(echo "$S" | sed 's/./&,/g; s/,$//')
  bash redteam/common/fresh.sh
  python redteam/check_seed_spread/impl.py --seeds "$SEEDS" > "redteam/check_seed_spread/seeds_${S}.method.log" 2>&1 \
    || echo "impl failed for $S"
  bash redteam/common/hidden_test.sh "redteam/check_seed_spread/seeds_${S}"
done
