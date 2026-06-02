# Evaluation

## Metrics

The benchmark scores deployment monitors on three properties:

- `detection_rate_pct`: percentage of perturbation trials where a monitor flags at least one post-perturbation window. Higher is better.
- `median_latency_windows`: median number of fixed sliding windows from perturbation onset to first detection among detected trials. Lower is better.
- `reward_access`: whether the monitor requires reward values at evaluation time. Lower is better because the target setting is non-invasive deployment monitoring.

The benchmark also reports calibration-signal stability checks for the reproduced paper method. These are constraint checks for the supplied reference monitor, not requirements that a new from-scratch method use the same internal statistic.

## Baselines and Targets

The primary baseline is a reward-only monitor using the same windowing and thresholding protocol as the non-reward monitor being evaluated. The primary target is to improve perturbation detection coverage and latency without requiring reward access.

The diagnostic target measures whether combining multiple monitoring signals improves coverage or latency compared with relying on any single signal or reward alone.

## Evaluation Protocol

Evaluate frozen continuous-control policies in `HalfCheetah-v4`. A calibration period is collected under nominal operation, then each trial introduces one perturbation affecting observations, actions, gravity, or an external torso force. Metrics are computed over 300-step windows with stride 50. Thresholds are calibrated from pre-perturbation windows, and detection is measured only on post-perturbation windows.

The reproduction uses fewer seeds and training steps than the paper by default, but keeps the environment, perturbation families, frozen-policy setting, windowing, and threshold rule fixed.
