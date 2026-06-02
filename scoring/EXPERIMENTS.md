# Experiment Overview

## perturbation_detection

Tests whether a deployment monitor can detect agent-side and environment-side perturbations in frozen continuous-control agents. The experiment compares detection coverage, latency, and whether reward access is required.

## diagnostic_channels

Tests whether monitoring multiple diagnostic signals improves coverage and latency compared with relying on any one signal. The purpose is to establish complementarity across failure modes.

## stable_coupling

Tests whether the nominal calibration period produces a stable monitor signal on its expected scale and stays within the declared valid range. This is a calibration-quality check for the supplied benchmark result, not a requirement that every future method use the same internal signal.
