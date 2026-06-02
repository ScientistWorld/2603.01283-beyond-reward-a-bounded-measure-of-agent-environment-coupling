# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-02 02:54] - secondary_claims
- Implemented and validated the paper's Information Digital Twin pipeline for HalfCheetah interaction streams.
- Reproduced the core IDT-over-reward perturbation detection claim at reduced scale with SAC/PPO, three seeds, and all eight perturbations.
- Reproduced secondary stable-coupling and diagnostic-channel complementarity claims at reduced scale.

### [2026-06-02 03:20] - core_claim_plus
- Continuation audit reset the milestone to `core_claim_plus`.
- Found and fixed runner issues in action-noise stream recording and gravity persistence after perturbation onset.
- Strengthened evaluation to recompute scores from per-trial artifacts instead of trusting method-authored aggregate scores.
- Submitted a fresh scale-3 reproduction job to regenerate scores after the fixes.

### [2026-06-02 03:41] - secondary_claims
- Corrected scale-3 job completed successfully on SAC/PPO, seeds 0, 1, and 2, across all eight HalfCheetah perturbations.
- Restored `secondary_claims`: IDT detected `79.17%` of perturbation trials versus reward at `43.75%`, with median latency `58` versus `83` windows and no reward-access requirement.
- Reproduced stable bounded coupling with nominal `P = 0.312 ± 0.015` and no classical-bound violations.
- Reproduced diagnostic-channel complementarity in coverage: the IDT channel union detected more trials than any individual channel; latency complementarity was partial because `Hb` was faster but much lower coverage.

### [2026-06-02 04:20] - secondary_claims
- Final verification kept the milestone at `secondary_claims`.
- Cleaned tracked generated job and trajectory artifacts from git.
- Removed method-specific details from the method-agnostic evaluation briefing.
- Fixed train/test slice selection to hash stable trial metadata rather than method result values.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-02 04:44] - secondary_claims
- Final verification rechecked method/problem separation, scoring coefficients, train/test slicing, download portability, and validation.
- Kept `secondary_claims`: reduced-scale scores still support the core detection claim and secondary calibration/channel claims.
- Noted that root `README.md` and `manifest.json` are busy device-node mounts in this session; the benchmark code, scoring files, scripts, and documentation remain valid.

## Stop Justification
- Completed at milestone `secondary_claims`.
