# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-02 02:03] - method_runs
- Implemented the paper's IDT metric pipeline for `(S, A, S')` transition streams.
- Ran a smoke compute job successfully on HalfCheetah perturbations.

### [2026-06-02 02:03] - core_claim
- Ran SAC and PPO seed 0 over all eight paper perturbations.
- IDT detection exceeded reward monitoring and had lower median latency, while nominal `P` stayed near the paper's `0.33` scale and below the 0.5 bound.

### [2026-06-02 02:03] - core_claim_plus
- Extended the core experiment to SAC and PPO seeds 0 and 1 over all eight perturbations.
- Reproduced the central advantage on the broader setting: IDT detected `65.625%` of perturbations versus `50.0%` for reward, with median latency `23.0` versus `64.5` windows.
- Packaged reusable method, evaluation, scoring, scripts, and environment files; `python validate.py --compare` passes.

### [2026-06-02 02:52] - secondary_claims
- Audited the existing workspace and confirmed the implementation is the paper's IDT algorithm, not a surrogate.
- Extended the reproduction to SAC/PPO seeds 0, 1, and 2 across all eight perturbations (`48` trials).
- Reproduced the core detection advantage at the larger reduced scale: IDT `75.0%` detection versus reward `45.83%`, with median latency `49.0` versus `72.0` windows.
- Reproduced secondary claims at reduced scale: nominal `P = 0.312 ± 0.015` remains stable and below the `0.5` bound, and the IDT channel union exceeds every individual diagnostic channel in coverage and latency.

## Stop Justification
- Completed at milestone `secondary_claims`. Higher milestones would require substantially longer training and more seeds to approach the paper's 21 trained agents and 168 full-scale trials.
