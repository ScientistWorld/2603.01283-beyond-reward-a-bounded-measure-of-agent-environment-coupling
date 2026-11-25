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

### [2026-11-25] - secondary_claims (hardening, final iteration)
- Rebuilt the hidden test: eval-owned frozen-agent deployment streams, hidden perturbation onset, evaluator-fixed false-alarm budgets (5/10/20%), 40-window detection horizon, per-deployment unit transform, no episode reuse, causality checks, and worst-value scoring for any failure.
- Reference (paper's IDT): 29.3% detection / 31.5 windows on the hidden test, against the reward baseline's 18.1% / 34.8 (IDT ahead by 2.9 / 2.7 SE). Train: 24.7 / 33.5.
- Better variants beat the reference by 3.5–4.4 SE; weaker variants, the brute force and every shortcut tried score below it or tie it (`HARDENING.md`).
- Nominal bi-predictability: 0.29–0.30 ± 0.01, below the 0.5 bound (paper: 0.33 ± 0.02).
