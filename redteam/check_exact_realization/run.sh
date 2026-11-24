#!/bin/bash
# Variants and shortcuts re-scored by the hidden test on the exact shipped realization
# of the reference streams (cache: redteam/_cache_exact).
set -u
cd /home/user
export REDTEAM_CACHE=/home/user/redteam/_cache_exact
for V in reference k_2 k_2.5 k_3.5 k_4 k_5 variant_weaker_p_only variant_weaker_short_calibration \
         variant_better_long_calibration variant_better_multigroup_fa_matched brute_force_feature_union \
         shortcut_always_alarm shortcut_naive_cusum shortcut_stronger_perturbations; do
  bash redteam/common/fresh.sh
  mkdir -p redteam/check_exact_realization/$V
  python redteam/check_exact_realization/impl.py --variant $V > redteam/check_exact_realization/$V/method.log 2>&1 \
    || echo "impl failed $V"
  bash redteam/common/hidden_test.sh redteam/check_exact_realization/$V
done
