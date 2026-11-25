> Historical note (written before the hardening iteration). The current test design, scoring and shortcut checks are described in `HARDENING.md`, `briefing/evaluation.md` and `scoring/`.

# Train/Test Evaluation Design Notes

## What I Checked

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json` side by side.
- Confirmed the split evaluators score method output artifacts (`results.json`) and do not execute or import `method/`.
- Confirmed `evaluate_test.sh` points at `eval/test/` and writes `scoring/scores_test.json`; `evaluate_train.sh` writes `scoring/scores_train.json`.
- Confirmed there is no hardcoded method default such as `METHOD_NAME=...`.
- Grepped for train/test cross-imports and paper-agreement metric names; none were present after edits.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.
- Ran `bash -n` on both train/test evaluation scripts.

## What Changed

- Fixed a holdout-leak pattern in the first-pass split. The visible train evaluator previously contained generic train/test complement selection logic, so a future agent could infer the held-out slice from the visible evaluator. Train now exposes only a salted visible selector.
- Changed the held-out test selector to exclude train-selected trials and then apply a separate hidden salt to choose a matched held-out trial per algorithm/perturbation group. On the normal three-seed reproduction this yields one visible train trial and one held-out test trial per `(algo, perturbation)` group, leaving one reserve trial unscored by either slice.
- Added provenance markers describing the split strategy for train and test outputs.
- Added the required `description` field to every metric in `scoring/reference.json`.
- Increased the `reward_access` penalty from `-0.2` to `-0.35` so reward-dependent shortcuts are penalized more strongly.
- Set `stable_coupling.baseline_p_mean` to coefficient `0.0`. The nominal level is still reported, but it no longer rewards tuning toward a specific reference value; stability and classical-bound compliance remain scored constraints.

## Runtime Concerns For Next Iteration

- The new split assumes at least two trials in every `(algo, perturbation)` group and is calibrated for the normal three-seed reproduction. Smoke artifacts with only one seed per group will fail train/test scoring by design.
- The evaluator can penalize declared reward-monitor baselines via `reward_access`, but it cannot cryptographically prove that an arbitrary future method did not use reward internally before writing `results.json`.
- The train/test split is seed-level within the same perturbation families, not a new OOD perturbation family. This keeps difficulty calibrated, but it mainly detects overfit to visible seeds rather than shortcuts that generalize across seeds while exploiting the fixed perturbation set.
