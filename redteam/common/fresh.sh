#!/bin/bash
# Clear the method artifact and score files so no state leaks between runs
# (the harness scores a fresh container; a crash must not inherit old scores).
cd /home/user
rm -f outputs/reproduction/results.json scoring/scores_test.json scoring/scores_train.json
mkdir -p outputs/reproduction
