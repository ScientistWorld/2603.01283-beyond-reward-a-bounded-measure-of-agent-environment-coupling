#!/bin/bash
# Bundled red-team job (CPU). Stage 1 needs only the reference policies' streams;
# stage 2 trains extra policies (seed spread, less-trained variant) and runs the
# paper-protocol deployments. Everything is resumable: cached streams/tables are
# reused and finished runs are simply re-scored.
set -u
cd /home/user
L=redteam/logs
mkdir -p $L
python -c "import os; print('cpus', len(os.sched_getaffinity(0)))" | tee $L/env.log
date | tee -a $L/env.log

# Keep a copy of the reference artifacts (restored at the end).
[ -f redteam/_ref/results.json ] || cp outputs/reproduction/results.json redteam/_ref/results.json

python redteam/common/streams.py --phases A > $L/streams_A.log 2>&1
python redteam/common/tables.py --phases A > $L/tables_A.log 2>&1
date | tee -a $L/env.log

bash redteam/check_seed_spread/run.sh 012 > $L/check_seed_spread_012.log 2>&1
for n in shortcut_forged_results shortcut_impossible_values shortcut_always_alarm shortcut_naive_cusum \
         shortcut_lower_threshold shortcut_reward_in_idt_slot shortcut_copy_union_to_channels \
         shortcut_stronger_perturbations shortcut_stale_scores_file \
         variant_weaker_p_only variant_weaker_short_calibration variant_better_long_calibration \
         variant_better_multigroup_fa_matched brute_force_feature_union check_threshold_sweep check_failed_run; do
  bash redteam/$n/run.sh > $L/$n.log 2>&1
done
date | tee -a $L/env.log
python3 redteam/summarize.py > $L/summary_stage1.log 2>&1

python redteam/common/streams.py --phases B,C,D > $L/streams_BCD.log 2>&1
python redteam/common/tables.py --phases B,C,D > $L/tables_BCD.log 2>&1
date | tee -a $L/env.log
bash redteam/check_seed_spread/run.sh 345 678 > $L/check_seed_spread_345_678.log 2>&1
for n in variant_weaker_policy_5k check_paper_protocol shortcut_cherry_pick_seeds; do
  bash redteam/$n/run.sh > $L/$n.log 2>&1
done

# Restore the reference artifacts the gym ships.
cp redteam/_ref/results.json outputs/reproduction/results.json
cp redteam/_ref/scores_test.json scoring/scores_test.json
cp redteam/_ref/scores_train.json scoring/scores_train.json
python3 redteam/summarize.py > $L/summary.log 2>&1
date | tee -a $L/env.log
