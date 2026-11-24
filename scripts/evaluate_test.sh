#!/bin/bash
# Hidden test. Runs with no arguments: calls the monitor at scripts/monitor.sh on the held-out
# deployment streams in eval/test/data and writes scoring/scores_test.json.
# Any scores_test.json already on disk is removed first, so only this run's result can be ranked.
set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_test.json
python -m eval.test.evaluate --output scoring/scores_test.json "$@"
