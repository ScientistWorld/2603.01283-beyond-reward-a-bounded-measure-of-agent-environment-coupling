# Evaluation Targets

## Primary: perturbation_detection

Detect agent- and environment-side perturbations in frozen-agent deployment streams, quickly, at a false-alarm
cost fixed by the evaluator.
- **Metric**: `detection_rate_pct` (higher is better; coefficient 1.0). Perturbed deployments whose first alarm
  comes within 40 windows of the onset, averaged over the false-alarm budgets 5/10/20%.
- **Metric**: `mean_latency_windows` (lower is better; coefficient 0.5). Windows from onset to first alarm,
  misses = 40, averaged over the same budgets.
- **Constraint (enforced by the evaluator)**: false alarms. Thresholds are set on the nominal deployments, and an
  alarm before the onset counts as a miss.
- **Constraint (enforced)**: no reward access. Monitors never receive rewards. The `reward_monitor` baseline is
  computed by the evaluator.
- **Constraint (enforced)**: causal and deterministic scores, checked on truncated copies. A violation fails the
  whole run, which then gets detection 0 and latency 40. Invalid output for a deployment counts as an alarm on a
  nominal deployment and a miss on a perturbed one.
- **Baseline**: `reward_monitor`, scored on the same deployments and by the same rule.
- **How to run**: `bash scripts/evaluate.sh` on the visible training streams, or `bash scripts/evaluate_test.sh`
  for the hidden test (no arguments). Both score whatever `scripts/monitor.sh` runs.
- **Reference (hidden test)**: see `scoring/reference.json` (`results`). The paper's own numbers (89.3% vs 44.0%
  detection, 42 vs 184 windows median latency, at ±3σ with false alarms unmeasured) are kept under
  `_paper_results`. They are not on this scale.

The paper's secondary observations are properties of its own statistic, not targets for an arbitrary monitor, so
they are not scored. These are the nominal bi-predictability level below the 0.5 bound and the complementarity of
its four channels. Their values for the reference are reported in `redteam/hardening/summary.md`.
