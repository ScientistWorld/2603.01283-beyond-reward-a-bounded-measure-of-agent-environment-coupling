# Overview

- **Paper ID:** 2603.01283
- **Title:** Beyond Reward: A Bounded Measure of Agent-Environment Coupling
- **Domain:** Reinforcement Learning / Deployment Monitoring
- **TL;DR:** The paper proposes an information-theoretic digital twin that monitors closed-loop RL interaction quality and detects perturbations earlier than reward-based monitoring.

## Short Summary

The paper studies frozen SAC and PPO agents in MuJoCo HalfCheetah under sensor, actuator, gravity, and external-force perturbations. It defines bi-predictability as the fraction of observation-action-outcome information that is shared across the loop, then monitors this statistic and related entropy channels online. The reported results show substantially higher perturbation detection coverage and lower latency than a reward-only monitor.

## Key Results

- IDT union detection: 89.3% perturbation coverage versus 44.0% for reward monitoring.
- Median detection latency: 42 windows for IDT versus 184 windows for reward.
- Nominal trained-agent bi-predictability: approximately 0.33 ± 0.02, below the 0.5 classical bound.

---

# Problem Definition

## Research Question

How can a deployed reinforcement-learning controller be monitored for changes in the quality of its closed-loop interaction with the environment before those changes are reliably visible in task reward?

The setting is continuous-control deployment. A frozen policy acts in an environment, and the monitor observes the stream of current observations, actions, next observations, and optionally rewards. During deployment, perturbations may affect sensors, actuators, or environment dynamics. The goal is to detect these interaction degradations quickly and consistently.

## Why It Matters

Reward-based monitoring is often reactive: a deployment can drift or become poorly coupled before cumulative reward drops enough to trigger an alarm. Earlier detection enables fallback control, operator alerts, and future self-regulation while the policy is still operating.

## Success Criteria

A successful solution should detect a broad set of agent-side and environment-side perturbations at higher coverage and lower latency than a reward-only monitor, while remaining usable for frozen policies and matched time-window evaluation.

---

# Paper's Method

## Key Contribution

The paper introduces bi-predictability, a bounded information-theoretic measure of agent-environment coupling, and an Information Digital Twin (IDT) monitor that computes it online from the `(S, A, S')` interaction stream.

## Approach

The IDT records current observations, actions, and next observations from a frozen RL policy. Continuous variables are z-score normalized from a nominal calibration period, discretized into three bins, grouped by HalfCheetah body part, and converted into empirical joint distributions over sliding windows.

For each window, the monitor computes base-2 entropies, `MI(S,A;S')`, forward uncertainty `Hf = H(S'|S,A)`, backward uncertainty `Hb = H(S,A|S')`, predictive asymmetry `delta_h = Hf - Hb`, and `P = MI(S,A;S') / (H(S)+H(A)+H(S'))`. It calibrates each channel on nominal windows and flags a perturbation when any channel crosses a `±3σ` threshold. The union of `P`, `Hf`, `Hb`, and `delta_h` is the proposed detector.

## Main Claims

The primary claim is that IDT monitoring detects more deployment perturbations than reward monitoring and does so with lower latency, without requiring reward access. Secondary claims are that trained agents have stable nominal bi-predictability below the classical 0.5 bound and that the four diagnostic channels are complementary.

---

# Evaluation

## Metrics

The benchmark scores deployment monitors on three properties:

- `detection_rate_pct`: percentage of perturbation trials where a monitor flags at least one post-perturbation window. Higher is better.
- `median_latency_windows`: median number of fixed sliding windows from perturbation onset to first detection among detected trials. Lower is better.
- `reward_access`: whether the monitor requires reward values at evaluation time. Lower is better because the target setting is non-invasive deployment monitoring.

The benchmark also reports calibration-signal stability checks for the reproduced paper method. These are constraint checks for the supplied reference monitor, not requirements that a new from-scratch method use the same internal statistic.

## Baselines and Targets

The primary baseline is a reward-only monitor using the same windowing and thresholding protocol as the non-reward monitor being evaluated. The primary target is to improve perturbation detection coverage and latency without requiring reward access.

The diagnostic target measures whether combining multiple monitoring signals improves coverage or latency compared with relying on any single signal or reward alone.

## Evaluation Protocol

Evaluate frozen continuous-control policies in `HalfCheetah-v4`. A calibration period is collected under nominal operation, then each trial introduces one perturbation affecting observations, actions, gravity, or an external torso force. Metrics are computed over 300-step windows with stride 50. Thresholds are calibrated from pre-perturbation windows, and detection is measured only on post-perturbation windows.

The reproduction uses fewer seeds and training steps than the paper by default, but keeps the environment, perturbation families, frozen-policy setting, windowing, and threshold rule fixed.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-02 01:47] - core_claim_plus
- Scale-2 job completed successfully on SAC and PPO, seeds 0 and 1, all eight perturbations.
- IDT detected 65.625% of perturbations versus 50.0% for reward monitoring.
- IDT median latency was 23 windows versus 64.5 windows for reward monitoring.
- Nominal baseline coupling remained stable and below the bound: `P = 0.315`, `std = 0.016`, bound violations `0`.
- The expanded run is weaker than the seed-0 run, especially for PPO seed 1, but still supports the core claim across an additional seed setting.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 21m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 38m | **GPU**: 0.0h
- **Jobs**: 6 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: secondary_claims**

## Stop Justification
- Completed at milestone `secondary_claims`.
