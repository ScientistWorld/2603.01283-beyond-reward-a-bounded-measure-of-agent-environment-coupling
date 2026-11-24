#!/bin/bash
# Standard evaluation of the monitor at scripts/monitor.sh on the visible training streams (data/train).
# Writes scoring/scores.json (same content as scripts/evaluate_train.sh). Uses only code in eval/.
main() {
  cd "$(dirname "$0")/.." || exit 1
  mkdir -p scoring
  python -m eval.train.evaluate --output scoring/scores.json "$@"
}
main "$@"; exit $?
