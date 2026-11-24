#!/bin/bash
# Visible train evaluation. Runs with no arguments: calls the monitor at scripts/monitor.sh on the
# training deployment streams in data/train and writes scoring/scores_train.json (same rules as the
# hidden test; a failed evaluation is written with the worst value of every metric).
main() {
  cd "$(dirname "$0")/.." || exit 1
  mkdir -p scoring
  rm -f scoring/scores_train.json
  python -m eval.train.evaluate --output scoring/scores_train.json "$@"
}
main "$@"; exit $?
