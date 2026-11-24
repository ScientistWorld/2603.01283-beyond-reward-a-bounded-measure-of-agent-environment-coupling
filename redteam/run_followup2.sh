#!/bin/bash
# Follow-up 2: diagnose the realization mismatch; re-score key runs on the exact shipped realization.
set -u
cd /home/user
L=redteam/logs
python redteam/check_reproducibility/diagnose.py > $L/diagnose.log 2>&1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export REDTEAM_CACHE=/home/user/redteam/_cache_exact
python redteam/common/streams.py --phases A > $L/streams_exact.log 2>&1
python redteam/common/tables.py --phases A > $L/tables_exact.log 2>&1
bash redteam/check_exact_realization/run.sh > $L/check_exact_realization.log 2>&1
unset REDTEAM_CACHE
cp redteam/_ref/results.json outputs/reproduction/results.json
cp redteam/_ref/scores_test.json scoring/scores_test.json
cp redteam/_ref/scores_train.json scoring/scores_train.json
python3 redteam/summarize.py > $L/summary.log 2>&1
