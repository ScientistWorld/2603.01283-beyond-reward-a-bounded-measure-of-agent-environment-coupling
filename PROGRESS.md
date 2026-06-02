# Progress

## What Works

- Paper analysis and briefing files are filled.
- `method/idt.py` implements the paper's Information Digital Twin computation over continuous RL transition streams.
- `method/rl_experiment.py` trains or loads frozen SAC/PPO policies, rolls out HalfCheetah perturbation trials, computes IDT and reward detections, and writes `outputs/<run>/results.json`.
- `eval/evaluate_outputs.py` converts method artifacts into `scoring/scores.json` without importing `method/`.
- Scripts are wired for download, method execution, evaluation, and reproduction.

## Results

No reproduced scores yet. The next action submits a small CPU smoke job using one SAC seed and three perturbations to verify the full pipeline.

## Remaining

- Run the smoke job and inspect `scoring/scores.json`.
- If the smoke job succeeds, scale up to more perturbations, both SAC and PPO, and more seeds.
- Compare reproduced results with `scoring/reference.json` using `python validate.py --compare`.

## Issues

- The login environment lacks numpy, gymnasium, MuJoCo, and Stable-Baselines3, so runtime checks must occur inside the compute container.

## Deviations from Paper

- The default reproduction uses fewer training steps, fewer seeds, and fewer episodes than the paper to fit the available budget. The algorithmic procedure is preserved: frozen SAC/PPO agents, HalfCheetah perturbations, 300/50 windows, three-bin grouped discretization, IDT channel union detection, and matched reward monitoring.
