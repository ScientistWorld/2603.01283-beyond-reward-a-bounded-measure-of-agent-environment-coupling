# Evaluation Targets

## Primary: perturbation_detection

Tests whether a deployment monitor detects interaction perturbations reliably and early.
- **Metric**: `detection_rate_pct` (higher is better)
- **Constraint metric**: `median_latency_windows` (lower is better)
- **Constraint metric**: `reward_access` (lower is better)
- **How to run**: `bash scripts/evaluate.sh outputs/reproduction/results.json scoring/scores.json`

## Primary: diagnostic_channels

Tests whether the monitoring signal benefits from multiple complementary channels rather than a single scalar.
- **Metric**: `detection_rate_pct` (higher is better)
- **Constraint metric**: `median_latency_windows` (lower is better)
- **How to run**: `bash scripts/evaluate.sh outputs/reproduction/results.json scoring/scores.json`

## Constraint: stable_coupling

Checks that the nominal calibration signal remains stable and below its theoretical upper bound.
- **Metric**: `baseline_p_mean` (reported for the supplied reference monitor's signal scale; not directly optimized)
- **Constraint metric**: `baseline_p_std` (lower is better for calibration stability)
- **Constraint metric**: `classical_bound_violations` (lower is better)
- **How to run**: `bash scripts/evaluate.sh outputs/reproduction/results.json scoring/scores.json`
