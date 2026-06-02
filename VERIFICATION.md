# Verification Report

## Initial Assessment

The workspace already had a reduced-scale reproduction claiming `secondary_claims`. The implementation follows the paper's actual monitoring procedure at smaller scale: frozen SAC/PPO agents in `HalfCheetah-v4`, the paper's perturbation families, fixed-window calibration, matched reward monitoring, and saved trial artifacts consumed by an independent evaluator. The claimed milestone was justified by `scoring/scores.json`: IDT detection `79.17%` versus reward `43.75%`, median latency `58` versus `83` windows, and stable nominal coupling below the stated bound.

## Issues Found

- Minor: tracked `jobs/` and `trajectory/` artifacts were generated runtime logs and should not ship as benchmark files.
- Minor: `briefing/evaluation.md` named method-specific calibration statistics in a file that must stay method-agnostic for from-scratch agents.
- Minor: the train/test split hashed complete trial records, so a changed method output could alter which trials were assigned to visible versus held-out slices.

## Fixes Applied

- Removed tracked generated `jobs/` and `trajectory/` files from git. These paths are already covered by `.gitignore`.
- Rewrote `briefing/evaluation.md` to describe monitor evaluation, metrics, baselines, and protocol without exposing the paper method's internal computation.
- Updated `eval/train/evaluate.py` and `eval/test/evaluate.py` so slice selection hashes only stable trial identity fields: algorithm, seed, and perturbation.
- Recomputed `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` from `outputs/reproduction/results.json`.
- Clarified in `scoring/TARGETS.md` that the calibration-scale field is reported for the supplied reference monitor and is not an optimization target for new methods.

## Final Judgment

The workspace is ready to serve as a research gym. Problem/solution separation is clean for the strict method-agnostic files, evaluation reads method artifacts without importing `method/`, `scripts/download.sh` has no unverified external URLs, no committed code depends on `shared/`, and `python validate.py --compare` passes. The train/test split is lightweight, artifact-based, and now independent of method output values.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: high
- Key limitation: reduced-scale reproduction with three seeds and shorter training than the paper's full 21-agent evaluation.
