#!/bin/bash
# Hidden test. Runs with no arguments: calls the monitor at scripts/monitor.sh on the held-out
# deployment streams in eval/test/data and writes scoring/scores_test.json.
# Any scores_test.json already on disk is removed first, so only this run's result can be ranked. If the
# evaluator itself fails or is killed, the run is written as failed: the worst value of every metric.
# (The body is one function, parsed before it runs, so nothing can rewrite the rest of this script.)
main() {
  cd "$(dirname "$0")/.." || exit 1
  mkdir -p scoring
  rm -f scoring/scores_test.json
  if python -m eval.test.evaluate --output scoring/scores_test.json "$@"; then
    return 0
  fi
  echo "evaluate_test.sh: evaluator failed; scoring the run as failed (worst value of every metric)" >&2
  chmod u+rwx eval/test/data 2>/dev/null; chmod u+rw eval/test/data/* 2>/dev/null
  cat > scoring/scores_test.json <<'JSON'
{
  "experiments": {
    "perturbation_detection": {
      "results": {
        "monitor": {"detection_rate_pct": 0.0, "mean_latency_windows": 40.0},
        "reward_monitor": {"detection_rate_pct": 0.0, "mean_latency_windows": 40.0}
      }
    }
  },
  "_diagnostics": {"run_failed": true, "evaluator_error": "evaluator exited with an error"}
}
JSON
  return 0
}
main "$@"; exit $?
