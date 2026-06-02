# Reproduction Milestones

**Current: core_claim_plus**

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

## Stop Justification
- Not stopped; a fresh job is pending to verify the corrected runner and restore or revise the milestone.
