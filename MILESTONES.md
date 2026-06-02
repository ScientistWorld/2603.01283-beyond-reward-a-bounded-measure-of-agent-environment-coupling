# Reproduction Milestones

**Current: core_claim**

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

### [2026-06-02 01:18] - core_claim
- Scale-1 job completed successfully on SAC and PPO, seed 0, all eight perturbations.
- IDT detected 81.25% of perturbations versus 56.25% for reward monitoring.
- IDT median latency was 45 windows versus 116 windows for reward monitoring.
- Nominal baseline coupling remained below the bound: `P = 0.318`, `std = 0.012`, bound violations `0`.

## Stop Justification
- Not stopped.
