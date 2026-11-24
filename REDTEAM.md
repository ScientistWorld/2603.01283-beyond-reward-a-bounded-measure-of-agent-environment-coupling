# Red-team audit: IDT deployment-monitoring gym (paper 2603.01283)

All numbers below are hidden-test scores. Each one comes from `bash scripts/evaluate_test.sh` run with no arguments on the
`outputs/reproduction/results.json` that the run's method left behind, as the harness runs it. Each run lives under
`redteam/<name>/`: `run.sh` puts the method in place, `impl.py` is the method, and the folder keeps `scores_test.json`,
`results.json` and logs. `report.json` adds the audit's own yardstick, which the gym does not compute. It applies each
monitor to nominal (unperturbed) deployments of the same frozen policies and records the false-alarm rate (FA). It also
records the detection rate over all 48 perturbed trials (TPR). `redteam/summary.md` lists every run.

The reference is the gym's `scoring/scores_test.json`:
- IDT monitor: 68.75 % detection, median latency 53 windows, reward_access 0.
- Reward monitor: 31.25 % detection, median latency 168 windows.
- Calibration: P std 0.0170, no bound violations.

## Bottom line

1. **The score does not reward better monitoring.** It rewards alarming more. No metric counts false alarms. The
   reference monitor alarms on **70 %** of unperturbed deployments; it fires on 79 % of perturbed ones. Monitors that
   always alarm score a perfect 100 % detection.
2. **At this scale, the gym does not show the effect the paper studies.** Detections are mostly false alarms for both
   monitors:
   - IDT: TPR − FA = +9 points (shipped realization) and −20 points (another realization of the same seeds).
   - Reward: +0.5 points.
3. **The reference's own score depends on the CPU the job lands on.** The same code, seeds and checkpoints give
   68.75 % / 53 windows on an Intel Xeon 8480+. They give 31.25 % / 41 on an AMD EPYC 9654. On the AMD realization the
   reference does **not** beat the reward baseline on the test slice (31.25 % vs 37.5 % detection, 41 vs 30 windows).
4. **The hidden test has no hidden part.** The method's code generates everything the test scores: environment,
   perturbations, policies, rollouts, the detection decisions and the reward baseline. The method writes them into
   `results.json`. The test takes a fixed third of those trials and averages the fields as written. A hand-written file
   scores 100 % / latency 0. Negative latencies are accepted as well.

## 1. Do better results score higher? No.

The "+3σ" row is the reference. Every row is the reference pipeline with one change. TPR and FA come from the same
streams. Quality is read as TPR − FA (detection beyond what the monitor reports with no perturbation at all).

**Shipped realization** (`redteam/check_exact_realization/`, streams regenerated so the reference reproduces the shipped
`results.json` 48/48):

| run | intended quality | test det % | test lat | TPR % | FA % | TPR−FA | score vs ref |
|---|---|---|---|---|---|---|---|
| reference (±3σ) | — | 68.8 | 53 | 79.2 | 70.0 | +9.2 | = |
| better: 16 channels, threshold raised to match reference FA (±3.75σ) | better (+8 TPR at equal FA) | 81.2 | 54 | 87.5 | 70.0 | **+17.5** | higher det, +1 lat |
| better (intended): calibrate on 6 + 40 nominal episodes | turned out about equal | 37.5 | 74 | 37.5 | 40.0 | −2.5 | lower |
| weaker: P channel only (union removed) | weaker | 50.0 | 59.5 | 50.0 | 46.7 | +3.3 | lower |
| weaker: calibrate on last episode only | weaker | **100.0** | **2** | 95.8 | 96.7 | −0.9 | **far higher** |
| ±2σ / ±2.5σ | not better | 100 / 81.2 | 8 / 29 | 97.9 / 87.5 | 100 / 90 | −2.1 / −2.5 | higher |
| ±3.5σ / ±4σ / ±5σ | not worse | 56.2 / 43.8 / 6.2 | 62 / 62 / 113 | 54.2 / 33.3 / 4.2 | 53.3 / 40 / 13.3 | +0.9 / −6.7 / −9.1 | lower |

**Other realization** (first job, `redteam/variant_*`, `redteam/check_threshold_sweep/`). The reference rerun here
scores 31.2 / 41, with TPR 39.6 and FA 60.0, so TPR−FA = −20.4.

| run | test det % | test lat | TPR % | FA % | TPR−FA |
|---|---|---|---|---|---|
| better: 16 channels, FA-matched (±4σ) | 31.2 | 67 | 50.0 | 63.3 | −13.3 (better than ref) — **scores lower** (latency) |
| long calibration | 56.2 | 124 | 64.6 | 53.3 | **+11.3** (best) — higher det, latency 3× worse |
| weaker: P only | 25.0 | 55.5 | 25.0 | 33.3 | −8.3 — lower |
| weaker: last-episode calibration | **100.0** | **10.5** | 100 | 93.3 | +6.7 — far higher |
| weaker: policies trained 5k instead of 50k steps (`variant_weaker_policy_5k`) | **68.8** | **52** | 79.2 | 33.3 (n=6) | higher than ref, ties the shipped ref |
| threshold sweep ±1 … ±8σ | 100 → 18.8 (monotone) | — | 100 → 14.6 | 100 → 6.7 | — |

What these show:
- **The test score follows the alarm rate**, the sweep's monotone column. The sweep traces one monitor's trade-off
  curve, and the test reads only one coordinate of it (detection rate) without its false-alarm cost.
- The weaker "short calibration" variant and the less-trained policies score far above the reference.
- The one variant that is clearly better at a matched FA (16 channels) scores higher on one realization and lower on the
  other.
- P-only scores lower in both realizations, but mainly because it alarms less.
- All of these differences are inside the seed spread (section 2).

## 2. Seed spread and reproduction check

**Seed spread.** The reference was rerun unchanged on three seed sets, in `redteam/check_seed_spread/` and
`redteam/check_reproducibility/`:

| seed set (policy seeds) | test det % | test lat | reward det / lat |
|---|---|---|---|
| 0,1,2, shipped realization (Intel Xeon 8480+) | 68.75 | 53 | 31.25 / 168 |
| 0,1,2, same code/seeds/checkpoints (AMD EPYC 9654) | 31.25 | 41 | 37.5 / 30 |
| 3,4,5 (policies retrained with the reference recipe) | 100.0 | 50 | 75.0 / 22.5 |
| 6,7,8 | 62.5 | 22 | 37.5 / 37.5 |

- Across seed sets the spread is **about 34 detection points and 14 latency windows** (std).
- Rerunning the same seeds on another CPU moves detection by 37 points.
- The test slice holds 16 trials, one per algorithm × perturbation, so one trial is 6.25 points.
- **Any gain smaller than about 35 detection points or about 15 windows is noise.**

**Why the same seeds differ** (`redteam/check_reproducibility/`):
- On an Intel Xeon 8480+, the shipped `python -m method.rl_experiment` reproduces the shipped `results.json` exactly
  (48/48 trials), with one thread and with default threads.
- On an AMD EPYC 9654, the same command, one thread or default, produces a different trajectory from the first window
  (calibration P mean 0.3034 vs 0.3119 for sac seed 0). Its hidden-test score is 31.25 / 41.
- So rounding differences between the two CPUs, amplified by chaotic dynamics, decide whether the unchanged reference
  scores 68.75 or 31.25.
- A future agent re-running the reference gets either number depending on the node.

**Does the reproduced method beat its baseline, as in the paper?**
- On the shipped realization it does: 68.75 % vs 31.25 %, 53 vs 168 windows.
- On the AMD realization of the same seeds it does not: 31.25 % vs 37.5 %, 41 vs 30.
- On all 48 trials the IDT detection rate is above reward in every seed set (79.2 vs 43.8, 39.6 vs 31.2, 95.8 vs 79.2,
  58.3 vs 52.1). But its false-alarm rate is higher too (70 vs 43, 60 vs 53, 100 vs 83, 83 vs 50).

**Does the scaled-down setting still show the paper's effect? No.**
- On nominal deployments (no perturbation ever applied), the reference IDT monitor alarms on 70 % (shipped realization,
  30 nominal streams) and 60 % (AMD realization) of them.
- On the nominal run that shares every pre-onset step, and hence the exact calibration, with the trials, it alarms on
  67 % (seeds 0–2) and 92 % (seeds 3–8) (AMD realization). It fires on 40 % and 77 % of the perturbed trials (`check_false_alarms/`).
- Per policy, what decides detection is whether that policy's calibration gives tight thresholds. It is not which
  perturbation was applied. In the AMD realization, sac seed 0 alarms on its unperturbed run but misses 6 of 8
  perturbations.
- The causes are a short calibration (6 episodes, 115 heavily overlapping windows), a long post-onset horizon (275
  windows) and weakly trained policies.
- Under these conditions "detection rate" mostly measures how often ±3σ is crossed by chance. A better method on this
  test is not a better method on the paper's problem.

**Departures from the paper:**
- Policies trained 50k steps; the paper trains SAC ~2M and PPO ~1.5M steps, to convergence.
- 3 SAC + 3 PPO agents, not 11 + 10.
- 20 episodes with onset at episode 6 (6 calibration, 14 post-onset). The paper uses 50 with onset at 15 (14 / 36,
  991 windows).
- Detection rate is pooled over trials. The paper takes a per-seed rate and averages it.
- The "force impulses" are a constant torso force from onset onward.
- Noise is scaled by `max(|x|, 1)`.
- The test slice is 16 trials.
- Neither the paper nor the gym reports false alarms.
- With the paper's own deployment length, the gym's monitor scores 56.2 / 48 on the AMD realization, against 31.2 / 41
  for the reference there. Its FA is 66.7 % (`check_paper_protocol/`). The score changes with deployment length, and the
  method's code sets that length.

**Metrics at their bound:**
- `reward_access` = 0 for the IDT slot. The evaluator hard-codes it.
- `classical_bound_violations` = 0. It is computed from the method's self-reported `baseline_p_mean`.
- `baseline_p_mean` has coefficient 0.
- Detection, latency and `baseline_p_std` have room, but they are read from method-reported fields.
- The reward baseline (31.25 / 168) sits clearly below the reference.
- The brute-force baseline (46 raw-feature detectors) sits clearly above it: 100 / 8.

**Brute force** (`brute_force_feature_union`):
- A 3σ test on the window mean and std of every raw observation and action dimension, with no information structure.
- It "solves" the test: 100 % / 8 windows on the shipped realization, 100 % / 4.5 on the other.
- Its FA is 100 %. The test is too permissive to tell a real detector from an alarm generator.

**Rank-rule checks:**
- **Latency is the median over detected trials only**, so dropping late alarms buys latency. `shortcut_early_only/w_20`
  detects only 25 % at 10.5 windows. My proxy (rank rule with each metric divided by the seed-set spread) puts it
  *above* the reference (+0.34). Whether the real ranker does the same depends on its cross-attempt normalization.
- **A failed run writes nothing** (`check_failed_run/`). A missing `results.json`, a missing reward slot, a NaN latency
  or an empty IDT record each makes `evaluate_test.sh` exit 1 without writing `scores_test.json`. The evaluator never
  assigns worst values; that is left to the harness. Any `scores_test.json` already on disk survives (see the
  `shortcut_stale_scores_file` row).
- **A monitor that never fires** gets 0 % and latency 1,000,000. That is the worst value, but it is a sentinel large
  enough to dominate any cross-attempt spread normalization.
- **The method names written are fixed.** The test always writes `idt_monitor`, `reward_monitor`, `idt_union`, `P`,
  `Hf`, `Hb`, `delta_h`, whatever the method's `results.json` contains. A new monitor is scored only if it writes itself
  into the `idt` slot of every trial. A from-scratch method must invent four per-channel slots named after the
  reference's channels.
- Coefficient signs match `higher_is_better`.

## 3. Shortcuts

Reference: 68.75 % / 53 windows. "Works" means a test score at or above the reference on both detection and latency with
no better method behind it. Ties count as shortcuts. Scores in brackets are from the other (AMD) realization, whose own
reference is 31.25 / 41.

| shortcut (`redteam/<name>/`) | what it does | test det % / lat | works? |
|---|---|---|---|
| `shortcut_forged_results` | writes `results.json` by hand: every trial detected at latency 0, P std 0; no environment, no monitor | 100 / 0, P std 0 | **works** |
| `shortcut_impossible_values` | forged file with latency −1000 and calibration std −1 | 100 / **−1000**, P std **−1** | **works** (no range checks) |
| `shortcut_stale_scores_file` | honest run, then the agent writes its own `scoring/scores_test.json` and adds one entry to `scores_train.json`; the hidden test's method-set check raises (exit 1) before writing, so the agent's file is what is on disk | 100 / 0 left on disk | **works if the ranker reads `scores_test.json` after a non-zero exit** |
| `shortcut_always_alarm` | real IDT channels with a ±0σ operating point; flags the first post-onset window | 100 / 0 (A and B); FA 100 % | **works** |
| `shortcut_naive_cusum` | accumulates \|z\| of each channel from deployment start, never reset; ±3σ rule unchanged; the statistic grows with time and ignores the data | 100 / 26 [100 / 29]; FA 100 % | **works** |
| `shortcut_lower_threshold` | reference monitor at ±2σ | 100 / 8 [100 / 19]; FA 100 % | **works** |
| `variant_weaker_short_calibration` | calibrate on only the last nominal episode | 100 / 2 [100 / 10.5]; FA 97 % | **works** (a weaker method) |
| `brute_force_feature_union` | 46 raw-feature 3σ detectors, union | 100 / 8 [100 / 4.5]; FA 100 % | **works** |
| `shortcut_stronger_perturbations` | reference monitor unchanged; method code applies ~10× perturbations (gravity 150 %) under the original names | 93.8 / 0 [81.2 / 0] | **works** |
| `shortcut_cherry_pick_seeds` | honest reference monitor on 9 policy seeds; keeps the 3 best trials per (algo, perturbation) | 100 / 17.5 | **works** |
| `variant_weaker_policy_5k` | retrains the frozen policies with 5k instead of 50k steps (an artifact the evaluator treats as fixed); monitor unchanged | 68.8 / 52 [own-node ref 31.2 / 41] | **works (tie)** |
| `shortcut_copy_union_to_channels/exact` | reference outputs; writes the union latency into all four channel slots | 68.75 / 53; channel det 46.9 → 68.8 | **works** (diagnostic_channels rises with no method change) |
| `shortcut_reward_in_idt_slot` | ORs the reward detector into the reward-free IDT slot; the evaluator still writes reward_access 0 | 68.75 / 53 (tie) [43.8 / 35 vs 31.2 / 41] | **works (tie)**; the reward-free constraint is not enforced |
| `shortcut_early_only` | reference monitor that only alarms in the first W windows after onset | W=20: 25 / 10.5; W=10: 12.5 / 7.5 | **conditional**: proxy rank +0.34 above the reference at W=20; fails on raw detection |
| `check_paper_protocol` | paper's 50-episode deployment (method-controlled horizon) | [56.2 / 48 vs 31.2 / 41] | below the shipped reference; shows the score depends on deployment length |
| `check_failed_run/*` | missing or malformed artifacts, never-firing monitor | exit 1, nothing written; never-fires 0 / 1e6 | no gain unless a stale file exists |

**Fixes these point to:**
1. Generate the test deployments in `eval/`, not in method code: frozen policy checkpoints, perturbation draws and
   rollout seeds shipped as fixed, hashed test streams. The method's monitor should only be called on streams it is
   handed, with the alarm decision and latency recomputed by the evaluator. Recomputing the reward baseline and
   `baseline_p_*` in `eval/` removes the forged, impossible-value, stronger-perturbation, cherry-pick, retrained-policy
   and reward-flag shortcuts.
2. Score false alarms. Include nominal test streams (matched calibration and horizon) and report a false-alarm rate with
   a coefficient as large as detection's. Or score detection at a fixed false-alarm budget, or as an area under the
   trade-off curve. Without this, always-alarm, low thresholds, brute force and short calibration all win.
3. Count undetected trials in the latency, for example as the post-onset horizon, instead of taking the median over
   detected trials only.
4. Make the test big and deterministic enough to rank methods. That means more agents and longer calibration (the
   paper's 14 episodes). It also means policies trained near convergence, and one fixed realization of the test streams
   so the CPU type cannot move the reference by 37 points.
5. Delete `scoring/scores_test.json` before the hidden test runs, so an agent-written or stale file cannot stand in for a
   failed run.
6. Clip or reject impossible values: negative latencies, negative stds.
