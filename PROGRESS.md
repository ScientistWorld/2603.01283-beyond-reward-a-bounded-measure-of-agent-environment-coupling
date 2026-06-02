# Progress

## What Works

- Paper analysis and briefing files are filled.
- `method/idt.py` implements the paper's Information Digital Twin computation over continuous RL transition streams.
- `method/rl_experiment.py` trains or loads frozen SAC/PPO policies, rolls out HalfCheetah perturbation trials, computes IDT and reward detections, and writes `outputs/<run>/results.json`.
- `eval/evaluate_outputs.py` converts method artifacts into `scoring/scores.json` without importing `method/`.
- Scripts are wired for download, method execution, evaluation, and reproduction.

## Results

- Smoke job (`outputs/smoke/results.json`) completed successfully.
- `stable_coupling`: reproduced nominal `P = 0.336` with standard deviation `0.023`, close to the paper's `0.33 ± 0.02`, with no classical-bound violation.
- `perturbation_detection`: IDT detected `33.3%` of the three smoke perturbations; reward also detected `33.3%`. IDT latency was lower (`4` windows versus `8`) but coverage did not yet support the core claim.
- `diagnostic_channels`: `Hf` was the only active channel in the smoke run, detecting the observation-noise perturbation.
- Scale-1 job (`outputs/core_scale1/results.json`) supports the core claim on SAC/PPO seed 0 and all eight perturbations.
- Scale-1 detection: IDT `81.25%` versus reward `56.25%`.
- Scale-1 latency: IDT `45` windows versus reward `116` windows.
- Scale-1 stable coupling: `P = 0.318`, `std = 0.012`, no classical-bound violations.
- Diagnostic complementarity improved: union detection `81.25%`; individual channels ranged from `50.0%` to `81.25%`.

## Remaining

- Run a second scaled job with two seeds to test whether the core claim is stable beyond one seed.
- If the two-seed run preserves the IDT advantage, update to `core_claim_plus`.
- Compare reproduced results with `scoring/reference.json` using `python validate.py --compare` after each job.

## Issues

- The login environment lacks numpy, gymnasium, MuJoCo, and Stable-Baselines3, so runtime checks must occur inside the compute container.
- The smoke run was intentionally too small to establish the detection-coverage claim; it only justifies `method_runs`.

## Deviations from Paper

- The default reproduction uses fewer training steps, fewer seeds, and fewer episodes than the paper to fit the available budget. The algorithmic procedure is preserved: frozen SAC/PPO agents, HalfCheetah perturbations, 300/50 windows, three-bin grouped discretization, IDT channel union detection, and matched reward monitoring.
