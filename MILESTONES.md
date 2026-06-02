# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-02 00:58] - none
- Read the paper and identified the core method as IDT monitoring over `(S, A, S')` streams.
- Implemented the IDT computation: z-score normalization, three-bin discretization, HalfCheetah body grouping, entropy/MI channels, and `±3σ` detection.
- Implemented the scaled HalfCheetah SAC/PPO perturbation experiment and artifact-based evaluator.
- Prepared a CPU smoke job; milestone remains `none` until the job runs successfully.

### [2026-06-02 01:10] - method_runs
- CPU smoke job completed successfully end-to-end.
- The paper's actual IDT algorithm ran on HalfCheetah transition streams and produced `scoring/scores.json`.
- Smoke results: nominal `P = 0.336`, IDT detected 1/3 perturbations with latency 4 windows, reward detected 1/3 with latency 8 windows.
- Core claim is not yet supported because IDT and reward had equal detection coverage on the tiny smoke setting.

## Stop Justification
- Not stopped.
