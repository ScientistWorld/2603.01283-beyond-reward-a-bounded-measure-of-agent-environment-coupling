# Experiment Overview

## perturbation_detection

Tests whether a deployment monitor can detect agent-side and environment-side perturbations in frozen continuous-control agents. The experiment compares detection coverage, latency, and whether reward access is required.

## diagnostic_channels

Tests whether monitoring multiple diagnostic signals improves coverage and latency compared with relying on any one signal. The purpose is to establish complementarity across failure modes.

## stable_coupling

Tests whether the nominal calibration period produces a stable interaction-health signal on the expected scale and respects the theoretical bound used in the paper's claim.
