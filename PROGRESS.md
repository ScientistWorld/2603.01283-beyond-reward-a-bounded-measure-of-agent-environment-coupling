# Progress

## What Works

- Paper analysis and briefing files are filled.
- `method/idt.py` implements the paper's Information Digital Twin computation over continuous RL transition streams.
- `method/rl_experiment.py` trains or loads frozen SAC/PPO policies, rolls out HalfCheetah perturbation trials, computes IDT and reward detections, and writes `outputs/<run>/results.json`.
- `eval/evaluate_outputs.py` converts method artifacts into `scoring/scores.json` without importing `method/`; when per-trial artifacts are present, it recomputes detection coverage, latency, channel metrics, and stable-coupling scores from those trials instead of trusting method-authored aggregate scores.
- Scripts are wired for download, method execution, evaluation, and reproduction.
- `python validate.py --compare` passes with clean structure checks: `eval/` does not import `method/`, evaluation reads method artifacts, and committed code does not depend on `shared/` paths.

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
- Scale-2 job (`outputs/core_scale2/results.json`) completed successfully on SAC/PPO, seeds 0 and 1, all eight perturbations.
- Scale-2 detection: IDT `65.625%` versus reward `50.0%`.
- Scale-2 latency: IDT `23` windows versus reward `64.5` windows.
- Scale-2 stable coupling: `P = 0.315`, `std = 0.016`, no classical-bound violations.
- Scale-2 diagnostics: channel union `65.625%`; individual channels ranged from `46.875%` to `65.625%`. The larger setting preserves the IDT-over-reward advantage but reveals weaker PPO seed-1 sensitivity.
- Continuation audit found the implementation and evaluator trustworthy: method code implements the paper's IDT metric/detection procedure, and eval code independently aggregates method artifacts without importing `method/`.
- Scale-3 job (`outputs/core_scale3/results.json`) completed successfully on SAC/PPO, seeds 0, 1, and 2, all eight perturbations (`48` trials).
- Scale-3 detection: IDT `75.0%` versus reward `45.83%`.
- Scale-3 latency: IDT `49.0` windows versus reward `72.0` windows.
- Scale-3 stable coupling: `P = 0.312`, `std = 0.015`, no classical-bound violations.
- Scale-3 diagnostics reproduce complementarity: union detection `75.0%`, higher than every individual channel (`41.67%` to `64.58%`), and union latency `49.0`, lower than every individual channel (`56.0` to `73.5`).
- Continuation audit found two runner issues and fixed them before restoring the milestone: action-noise trials now record the action actually applied to MuJoCo, and gravity remains at the perturbed value across post-onset episode resets.
- The documented final output path is now `outputs/reproduction/results.json`; `scripts/run.sh`, `scripts/method.sh`, `scripts/reproduce.sh`, `scripts/evaluate.sh`, and `scoring/TARGETS.md` are aligned to that path.
- Corrected scale-3 job (`outputs/reproduction/results.json`) completed successfully after the stream-consistency fixes, covering SAC/PPO, seeds 0, 1, and 2, all eight perturbations, and `48` trials.
- Corrected scale-3 detection: IDT `79.17%` versus reward `43.75%`.
- Corrected scale-3 latency: IDT `58.0` windows versus reward `83.0` windows.
- Corrected scale-3 stable coupling: `P = 0.312`, `std = 0.015`, no classical-bound violations.
- Corrected scale-3 diagnostics: channel union detection `79.17%`, higher than every individual channel (`41.67%` to `58.33%`). Union latency is lower than `P`, `Hf`, and `delta_h`, but `Hb` detects faster at much lower coverage (`41.67%`), so the latency side of diagnostic complementarity is partial.

## Remaining

- Higher milestones would require broader training budgets: more seeds, longer SAC/PPO training, and closer matching to the paper's reported agent checkpoints and rollout counts.
- The current environment is packaged as a reusable benchmark: future agents can improve the method while keeping the same artifact format and evaluator.
- `secondary_claims` is restored based on the corrected reproduction. Higher milestones would require substantially more seeds, longer training, and closer matching to the paper's 21-agent/168-trial full setting.

## Issues

- The login environment lacks numpy, gymnasium, MuJoCo, and Stable-Baselines3, so runtime checks must occur inside the compute container.
- The smoke run was intentionally too small to establish the detection-coverage claim; it only justifies `method_runs`.
- The scale-3 result is below the paper's reported `89.3%` IDT detection rate, likely due to reduced training steps and fewer rollouts. It remains well above reward monitoring while preserving the no-reward-access constraint.
- `validate.py` is mounted read-only in this workspace, so its blind spot around missing score experiments could not be patched directly. The evaluator now emits all reference experiments from trial records, and `python validate.py --compare` still provides the structural comparison.

## Deviations from Paper

- The default reproduction uses fewer training steps, fewer seeds, and fewer episodes than the paper to fit the available budget. The algorithmic procedure is preserved: frozen SAC/PPO agents, HalfCheetah perturbations, 300/50 windows, three-bin grouped discretization, IDT channel union detection, and matched reward monitoring.

## Hardening (final iteration, 2026-11-25)

The benchmark now scores a monitor command (`scripts/monitor.sh`) on held-out deployment streams fixed by
`eval/`; see `HARDENING.md` for the design, the before/after numbers of every variant and shortcut, and what is
left to the grader. The paper's IDT reference scores 29.3% detection and 31.5 windows on the hidden test,
against 18.1% and 34.8 for the reward baseline. Two honest improvements score 41.6–42.5%. The job script
(`scripts/run.sh`) reproduces the data build, the reference and every hardening run end to end.
