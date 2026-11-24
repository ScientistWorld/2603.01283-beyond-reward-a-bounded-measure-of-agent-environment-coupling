#!/bin/bash
# Follow-up red-team job: reproducibility of the shipped reference + matched false alarms.
set -u
cd /home/user
L=redteam/logs
bash redteam/check_false_alarms/run.sh > $L/check_false_alarms.log 2>&1
bash redteam/check_reproducibility/run.sh > $L/check_reproducibility.log 2>&1
cp redteam/_ref/results.json outputs/reproduction/results.json
cp redteam/_ref/scores_test.json scoring/scores_test.json
cp redteam/_ref/scores_train.json scoring/scores_train.json
python3 redteam/summarize.py > $L/summary.log 2>&1
