#!/bin/bash
# Better variant: 16 IDT channels with a false-alarm-matched threshold; scored by the hidden test.
set -u
cd /home/user
bash redteam/common/fresh.sh
python redteam/variant_better_multigroup_fa_matched/impl.py > redteam/variant_better_multigroup_fa_matched/method.log 2>&1 \
  || echo "impl failed"
bash redteam/common/hidden_test.sh redteam/variant_better_multigroup_fa_matched
