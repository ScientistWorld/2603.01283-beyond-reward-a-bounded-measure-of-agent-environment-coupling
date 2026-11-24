#!/bin/bash
# Run the train/test scoring split against the existing final method artifact.

set -e

cd /home/user

bash scripts/evaluate_train.sh outputs/reproduction/results.json scoring/scores_train.json
bash scripts/evaluate_test.sh outputs/reproduction/results.json scoring/scores_test.json scoring/scores_train.json
