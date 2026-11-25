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

How can a deployed reinforcement-learning controller be monitored for changes in its closed-loop interaction with the
environment, quickly and without false alarms, before those changes are reliably visible in task reward?

The setting is continuous-control deployment. A frozen policy acts in an environment. An external monitor sees only
the stream of current observations, actions and next observations. It gets no rewards, no access to the policy's
internals, and no model of the environment. A short period at the start of the deployment is known to be nominal.
At some unknown later time a perturbation may hit the sensors, the actuators or the environment dynamics, and then
stay on. The monitor should raise an alarm soon after such a change, and rarely when nothing has changed.

## Why It Matters

Reward-based monitoring is often reactive. A deployment can drift, or become poorly coupled to its environment,
before cumulative reward drops enough to trigger an alarm. Earlier detection enables fallback control, operator
alerts and future self-regulation while the policy is still operating. A monitor is only useful if its alarms are
trustworthy. Detection therefore has to be measured at a fixed false-alarm cost.

## Success Criteria

A successful monitor detects a broad set of agent-side and environment-side perturbations, and detects them
sooner, than a reward-based monitor at the same false-alarm rate. It must do this without reward access, on agents
it has never seen, from variables given in unknown units. Its decisions must use only past data.

---

# Paper's Method

## Key Contribution

The paper introduces bi-predictability, a bounded information-theoretic measure of agent-environment coupling, and an Information Digital Twin (IDT) monitor that computes it online from the `(S, A, S')` interaction stream.

## Approach

The IDT records current observations, actions, and next observations from a frozen RL policy. Continuous variables are z-score normalized from a nominal calibration period, discretized into three bins, grouped by HalfCheetah body part, and converted into empirical joint distributions over sliding windows.

For each window, the monitor computes base-2 entropies, `MI(S,A;S')`, forward uncertainty `Hf = H(S'|S,A)`, backward uncertainty `Hb = H(S,A|S')`, predictive asymmetry `delta_h = Hf - Hb`, and `P = MI(S,A;S') / (H(S)+H(A)+H(S'))`. It calibrates each channel on nominal windows and flags a perturbation when any channel crosses a `±3σ` threshold. The union of `P`, `Hf`, `Hb`, and `delta_h` is the proposed detector.

In this gym the reference implementation (`method/idt.py`, `method/monitor.py`) outputs the union statistic per monitored window: the maximum over the four channels of |value − calibration mean| / calibration std. The paper alarms when this exceeds 3. Here the evaluator places the thresholds itself, at fixed false-alarm rates on nominal deployments, because the paper does not measure false alarms. At the paper's own rule (statistic > 3), the reference alarms on a large share of nominal deployments (`redteam/hardening/summary.md`).

## Main Claims

The primary claim is that IDT monitoring detects more deployment perturbations than reward monitoring and does so with lower latency, without requiring reward access. Secondary claims are that trained agents have stable nominal bi-predictability below the classical 0.5 bound and that the four diagnostic channels are complementary.

---

# Evaluation

## What is evaluated

A **monitor**: a command that reads one deployment stream of a frozen continuous-control agent and returns one
anomaly score per monitored time window. The evaluator decides where the alarms are, from the scores, at
false-alarm rates it fixes itself.

```
bash scripts/monitor.sh IN_DIR OUT_DIR
```

The evaluators call it once per deployment, with a fresh `IN_DIR` holding a single `<id>.npz`:

| key | shape / type | meaning |
|---|---|---|
| `obs` | (T, 17) float32 | observation the agent saw at step t |
| `actions` | (T, 6) float32 | action applied at step t |
| `next_obs` | (T, 17) float32 | observation after step t |
| `episode_start` | (T,) bool | step t is the first step of an episode (episodes are 1000 steps) |
| `calibration_steps` | int | steps `[0, calibration_steps)` are known to be nominal (14 episodes) |
| `window`, `stride` | int | 300 and 50 |
| `n_windows` | int | number of monitored windows; window `w` covers steps `[calibration_steps + w*stride, calibration_steps + w*stride + window)` |

It must write `OUT_DIR/<id>.npy`: a float array of length `n_windows`, higher = more anomalous.

Rules the evaluator enforces:
- **Causal and deterministic.** The score of window `w` may use only steps up to the end of window `w`. A third of
  the deployments is also run on a truncated copy, first. The shared windows must agree (relative tolerance 1e-6),
  otherwise the whole run is failed.
- **Valid output.** A missing, wrong-length or non-finite output for a deployment, or a crash, counts as an alarm at
  window 0 if the deployment is nominal and as a miss if it is perturbed.
- **Only the stream.** The monitor never gets rewards, labels, the perturbation onset or the agent's identity. The
  physics simulator packages are not importable while it runs: the environment is a black box.
- **Unknown units.** Each deployment's variables are given in arbitrary units. Every variable gets its own scale and
  offset for that deployment (`x -> s*(x + b)`, `s = ±2^k`, `k` in -2..2). `obs` and `next_obs` share the transform
  of each variable. Variable order, and so the body-part layout below, is kept.

Variable layout (HalfCheetah-v4): `obs[0:8]` positions/angles (root z, root angle, back thigh/shin/foot, front
thigh/shin/foot), `obs[8:17]` velocities in the same order with root x velocity first. `actions[0:3]` are the
back-leg torques, `actions[3:6]` the front-leg torques.

## Deployments

Frozen SAC and PPO agents on `HalfCheetah-v4` (Stable-Baselines3 default hyperparameters; SAC trained 200k steps,
PPO 1M steps; deterministic policies). Each deployment has 14 nominal calibration episodes, then 4 monitored
episodes, which make 75 windows. In a **perturbed** deployment, one perturbation starts at monitored episode 0, 1
or 2 and stays on until the end. Earlier monitored episodes are nominal, and the monitor is not told the onset. A
**nominal** deployment has no perturbation.

| type | parameter |
|---|---|
| actuator noise | Gaussian noise on actions, 1%, 3%, 4% |
| observation noise | Gaussian noise on observations, 1%, 3% |
| external force | constant 5 N or 10 N on the torso, x axis |
| gravity | 110% |

No monitored episode is shared between deployments. Each deployment's 14 calibration episodes are a random draw
from a pool of 40 nominal episodes of the same agent, and those are never monitored.

## Metrics (`scoring/reference.json`)

For each false-alarm budget alpha in {5%, 10%, 20%}, the threshold is set so that at most a fraction alpha of the
nominal deployments alarm anywhere in their 75 windows.

- `detection_rate_pct` (higher is better): percentage of perturbed deployments detected. A deployment is detected
  when its **first** alarm falls within the 40 windows (2 episodes) that start at the first window containing
  perturbed steps. An earlier alarm is a false alarm, and that deployment counts as missed. So does a first alarm
  after the 40 windows.
- `mean_latency_windows` (lower is better): windows from the first window containing perturbed steps to the first
  alarm, averaged over perturbed deployments. A miss counts as 40.

Both metrics are averaged over the three budgets. Only the order of a monitor's scores matters: rescaling them,
or raising them everywhere, changes nothing. Alarming more often only spends the false-alarm budget. Results
appear under `experiments.perturbation_detection.results`:
- `monitor`: the monitor at `scripts/monitor.sh`.
- `reward_monitor`: the baseline. This is a monitor of windowed mean reward, as |z| against the calibration
  windows, scored by the same rule. It is computed by the evaluator because monitors never see rewards.

Diagnostics (`_diagnostics`) list the per-budget values and the detection rate by perturbation, onset episode and
algorithm. They also give the AUROC of post-onset maxima, invalid outputs and causality checks.

## Splits

- **Train (visible):** `data/train/` has 4 agents (SAC and PPO, seeds 0 and 1), with 96 perturbed and 124 nominal
  deployments. Run `bash scripts/evaluate.sh` (writes `scoring/scores.json`) or `bash scripts/evaluate_train.sh`
  (writes `scoring/scores_train.json`).
- **Hidden test:** held-out agents trained with the same recipe (3 SAC, 3 PPO), with 288 perturbed and 228 nominal
  deployments. Same interface and rules. `bash scripts/evaluate_test.sh` writes `scoring/scores_test.json`.

The episode pack format and how to roll out more training episodes are described in `data/README.md`.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 38m | **GPU**: 0.0h
- **Jobs**: 13 total (6 completed, 2 failed)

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
