# Research Direction

## Research Problem

The problem is monitoring closed-loop RL deployments for degraded agent–environment interaction. The question is
whether an external monitor that sees only the observation–action–outcome stream can detect sensor, actuator and
dynamics changes. It should catch more of them, and sooner, than task reward, at a controlled false-alarm rate.

## Core Contribution

The paper's contribution is a non-invasive, reward-free monitor of the interaction stream that is calibrated on a
short nominal period. Improvements should stay within this setting: frozen black-box agents, a black-box
environment, and decisions from the stream alone.

## Approach Scope

Open directions include:
- the statistics computed from the stream (information-theoretic or otherwise), and how they are estimated,
  discretized and grouped;
- how the nominal calibration period is modelled;
- how deviations are aggregated over channels and over time (sequential or change-point detection);
- how the monitor copes with short calibration, subtle perturbations and agents it has not seen.

Models of nominal behaviour learned from the calibration prefix, or from the visible training agents, are in scope.

## Out of Bounds

- Replacing monitoring with policy retraining or adaptive control during the deployment.
- Using rewards, the simulator, the hidden test files, or state shared across monitor calls.
- Supervised classifiers of the benchmark's eight perturbation types.
- Changing the deployments, windows, onsets, false-alarm budgets or other evaluator settings.
