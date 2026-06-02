# Research Direction

## Research Problem

This benchmark is about monitoring closed-loop RL deployment health under perturbations. The relevant question is whether an external monitor can detect degradation in the agent-environment interaction earlier and more reliably than task reward.

## Core Contribution

The paper's contribution is an interaction-stream monitor based on information structure rather than policy internals or reward outcomes. Improvements should stay within deployment monitoring of `(observation, action, next observation)` streams or closely related non-invasive interaction signals.

## Approach Scope

Scientist agents may change discretization, density estimation, grouping, thresholding, calibration, channel aggregation, or statistical detection logic. They may also add attribution-oriented channels as long as the monitor remains non-invasive and evaluates frozen-agent deployment streams.

## Out of Bounds

- Replacing monitoring with policy retraining or adaptive control during the trial.
- Using reward values in a method claimed to be reward-free.
- Switching to a supervised classifier trained on the evaluation perturbation labels as the main method.
- Changing to an unrelated task where perturbations are easier to detect.
