# Evaluation

## Metrics

- `detection_rate_pct`: percentage of perturbation trials where a monitor flags at least one post-perturbation window. Higher is better.
- `median_latency_windows`: median number of sliding windows from perturbation onset to first detection among detected trials. Lower is better.
- `reward_access`: whether the monitor requires reward values at evaluation time. Lower is better because the deployment-monitoring target is non-reward interaction health.
- `baseline_p_mean`: average nominal coupling statistic during the calibration period. It is reported to check scale and stability.
- `baseline_p_std`: standard deviation of the nominal coupling statistic during calibration. Lower is better for a stable monitor.
- `classical_bound_violations`: whether the nominal coupling statistic exceeds the theoretical upper bound of 0.5. Lower is better.

## Baselines and Targets

The primary baseline is a reward monitor using the same sliding windows and the same three-standard-deviation thresholding protocol as the proposed non-reward monitor. The target is to improve perturbation detection coverage and latency while not requiring reward access.

The diagnostic-channel target measures whether multiple monitored channels provide complementary detection coverage compared with any single channel or reward alone.

## Evaluation Protocol

Evaluate frozen SAC and PPO agents in `HalfCheetah-v4`. A calibration period is collected under nominal operation, then each trial introduces one perturbation affecting actions, observations, gravity, or external torso force. Metrics are computed over 300-step windows with stride 50. Thresholds are calibrated from pre-perturbation windows and detection is measured only on post-perturbation windows.

The reproduction uses fewer seeds and training steps than the paper by default, but keeps the evaluation procedure, perturbation families, windowing, and threshold rule fixed.
