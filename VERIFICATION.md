> Historical note (written before the hardening iteration). The current test design, scoring and shortcut checks are described in `HARDENING.md`, `briefing/evaluation.md` and `scoring/`.

# Verification Report

## Initial Assessment

The workspace started this final verification pass at `secondary_claims`. The reduced-scale reproduction implements the paper's actual monitoring procedure: frozen SAC/PPO agents in `HalfCheetah-v4`, the paper's perturbation families, fixed-window calibration, matched reward monitoring, and saved trial artifacts consumed by an independent evaluator. The claimed milestone is justified by `scoring/scores.json`: IDT detection `79.17%` versus reward `43.75%`, median latency `58` versus `83` windows, and stable nominal coupling below the stated bound.

## Issues Found

- Minor: `scoring/EXPERIMENTS.md` described the calibration experiment using the paper's theoretical framing. That file is strictly method-agnostic, so the description should avoid method-specific hints.
- Minor: tracked `trajectory/*.jsonl` files are generated runtime logs and should not ship as benchmark files. They were already deleted in the working tree and are now staged for removal.
- Environment limitation: root `README.md` and `manifest.json` appear as busy character-device mounts in this session, which makes `git diff` report them as modified and prevents removal/restoration. They are system metadata files, not benchmark code, data, scripts, scoring, or documentation used by scientist agents.

## Fixes Applied

- Rewrote the `stable_coupling` description in `scoring/EXPERIMENTS.md` as a generic calibration-validity check.
- Kept the `trajectory/*.jsonl` removals and staged them for commit.
- Re-ran `python validate.py --compare`; all structure, scoring, import separation, shared-path, and train/test checks passed.
- Reviewed `scripts/download.sh`; no external datasets or pretrained weights are required, no URLs need verification, and there are no committed `shared/` references.

## Final Judgment

The workspace is ready to serve as a research gym. Problem/solution separation is clean for the strict method-agnostic files, evaluation reads method artifacts without importing `method/`, `scripts/download.sh` has no unverified external URLs, no committed code depends on `shared/`, and `python validate.py --compare` passes. The train/test split is lightweight, artifact-based, independent across modules, and uses stable trial identities rather than method output values.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium-high
- Key limitation: reduced-scale reproduction with three seeds and shorter training than the paper's full 21-agent evaluation.
