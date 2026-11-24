# Experiment Overview

## perturbation_detection

This experiment asks whether an external monitor can tell when a deployed agent's interaction with its
environment has changed, and how soon. The monitor sees only the observation, action and next-observation stream
of a frozen policy, plus a short stretch of operation known to be nominal. The change can come from the agent's
sensors or actuators or from the environment's dynamics. It starts at an unknown time and then persists. The
eight changes range from barely perceptible to obvious.

The comparison is made at a fixed false-alarm cost. The evaluator sets the alarm thresholds from deployments in
which nothing changes, so a monitor cannot buy detections with false alarms, and an alarm raised before the change
counts against it. The deployments come from agents the monitor has never seen, and the variables are in unknown
units. Two numbers are reported:
- how many changed deployments are caught within a bounded time after the change (`detection_rate_pct`),
- how quickly they are caught (`mean_latency_windows`, misses counted at the bound).

The reference point is a monitor that watches the task reward over the same windows and is scored by the same
rule. The paper's claim is that interaction-level monitoring catches more changes, and sooner, than reward
monitoring, without reward access. A better monitor raises both numbers on the hidden test's held-out agents.
