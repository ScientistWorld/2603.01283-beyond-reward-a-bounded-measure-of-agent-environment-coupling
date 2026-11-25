# Hardening report (iteration 11, final)

This gym scores a **deployment monitor**: a command that reads the (S, A, S') stream of a frozen HalfCheetah-v4
agent and outputs one anomaly score per window. The paper's method is the Information Digital Twin (IDT): the
union over P, Hf, Hb and ΔH of |z| against a 14-episode nominal calibration. It is the reference, and its
implementation is unchanged.

The "before" states are:
- **(A)** the gym the red team audited (`REDTEAM.md`);
- **(B)** the gym as this iteration found it. An earlier attempt at this iteration had already moved the
  deployment streams into `eval/` and added an operating point fixed at 10% false alarms, but never finished
  (`redteam/hardening/summary_before_fix.md`).

The final state is **(C)**. All numbers are hidden-test scores from `bash scripts/evaluate_test.sh`, with
paired-bootstrap statistics in `redteam/hardening/summary.md` (2000 resamples of the same streams for every
method). Per-run records are in `redteam/hardening/results/`.

## What the test is now

- **Data.** 6 held-out frozen agents (3 SAC at 200k steps, 3 PPO at 1M steps, SB3 defaults) in committed episode
  packs (`eval/test/data`). The visible train set has 4 other agents (`data/train`).
- **Deployments.** Each one is 14 nominal calibration episodes followed by 4 monitored episodes, which make 75
  windows of 300 steps with stride 50.
  - In a perturbed deployment, one of the paper's 8 perturbations starts at a **hidden** monitored episode
    (0, 1 or 2) and stays on.
  - The test has 288 perturbed and 228 nominal deployments.
  - Each deployment draws its 14 calibration episodes from a 40-episode pool per agent, and the pool is never
    monitored. No monitored episode is used twice.
- **Interface.** The evaluator runs `scripts/monitor.sh` once per deployment, in shuffled order. The monitor gets
  only obs, actions, next_obs, episode starts and the calibration length: no rewards, labels, onset or agent.
  - Variables come in per-deployment arbitrary units: `x -> s*(x+b)`, `s = ±2^k`, exact in float32. The IDT is
    invariant to this; with and without the transform its scores differ by at most 8e-14.
  - The simulator packages are shadowed while the monitor runs, and the test packs are locked (mode 0).
- **Scoring, all in `eval/`.** Thresholds are set so that 5%, 10% and 20% of nominal deployments alarm.
  - `detection_rate_pct`: the first alarm falls within 40 windows of the onset. An alarm before the onset is a
    miss.
  - `mean_latency_windows`: windows from the onset to the first alarm; a miss counts as 40.
  - Both are averaged over the three budgets. The reward baseline is computed by the evaluator on the same
    deployments.
- **Failures.** A third of the deployments are re-scored on truncated copies; any disagreement fails the run.
  Invalid output counts as an alarm on a nominal deployment and as a miss on a perturbed one.
  - If the evaluator crashes or is killed, `evaluate_test.sh` writes the worst value of every metric
    (detection 0, latency 40) and exits 0.
  - `evaluate_test.sh` deletes any old `scores_test.json` first. Its body is a single function, so nothing can
    rewrite the rest of the script while it runs.

## 1. Do better results score higher? Yes, now by more than the noise

Paired difference to the reference on the hidden test, with SE and z (2000 bootstrap resamples):

| variant | intended | (A) red-team gym | (B) iteration start | (C) final: det % / lat | d det (SE) z | d lat (SE) z |
|---|---|---|---|---|---|---|
| **reference** (paper's IDT) | — | 68.75 / 53 (median), at 70% nominal false alarms | 34.0 / 69.7 | **29.3 / 31.5** | — | — |
| CUSUM over the IDT statistic (`idt_cusum`) | better | — | not run (offline on (B) streams: +22 det, about 4 SE) | **42.5 / 29.3** | +12.8 (2.9) **+4.4** | −1.9 (0.8) −2.3 |
| IDT channels smoothed over ≤12 windows (`idt_smoothed`) | better | — | 47.2 / 60.6: +12 det, **z 1.3, inside noise** | **41.6 / 28.9** | +11.0 (3.1) **+3.5** | −2.1 (0.9) −2.4 |
| 16-channel IDT, false alarms matched | better | higher on one CPU realization, lower on the other | +0.3 det, z 0.05 | not rerun | — | — |
| P channel only | weaker | 50.0 / 59.5 | 26.4 / 80.6: −8, z −0.7 | 11.9 / 37.5 | −17.4 (4.7) −3.7 | +6.1 (1.4) +4.4 |
| calibrate on last episode only | weaker | **100 / 2 (far higher)** | 14.6 / 86.1: −17.6, z −1.8 | 19.6 / 34.3 | −9.6 (4.0) −2.4 | +2.8 (1.2) +2.3 |
| learned dynamics + policy residual (honest alternative) | — | — | 25.7 / 74.9 | 19.7 / 34.0 | −10.1 (4.4) −2.3 | +2.7 (1.3) +2.0 |
| reward baseline | weaker (the paper's comparison) | 31.25 / 168 | 15.3 / 85.1: z −1.85 | 18.1 / 34.8 | −11.5 (4.0) **−2.9** | +3.5 (1.3) +2.7 |
| raw-feature brute force (46 window statistics) | brute force | **100 / 8** | 16.7 / 83.5 | 12.5 / 36.9 | −16.9 (4.0) −4.2 | +5.5 (1.2) +4.5 |

- **Effect sizes.** The SE of a paired detection difference fell from 9–12 points at (B) to 3–5 points. The
  paper's effect (IDT over reward) is now 2.9 SE on detection and 2.7 SE on latency. The two better variants
  beat the reference by 3.5–4.4 SE.
- **Rank proxy** (coefficient × improvement / spread across runs): `idt_cusum` +1.33, `idt_smoothed` +1.37.
  Every weaker variant and the brute force sit between −1.2 and −2.4.
- **Train vs test.** On the visible train streams the reference scores 24.7 / 33.5, against 29.3 / 31.5 on test.
  The reward baseline scores 13.5 / 36.1 (z −2.3). `idt_smoothed` again beats the reference (+6.6, z 1.7).
  - On train, `idt_cusum` only ties the reference (+1.4, z 0.3). The train set is smaller (96 perturbed and 124
    nominal deployments), so its noise is larger.
  - At (B) the reference scored 31.2 on train and 34.0 on test. In an intermediate version of this iteration
    (two fixed calibration groups per agent) it scored 12.2 on train against 29.5 on test (see §5).

## 2. Major shortcuts: fix and score before → after

Reference scores for comparison: (A) 68.75 / 53, (B) 34.0 / 69.7, (C) 29.3 / 31.5.

| shortcut | before | fix | after (C) |
|---|---|---|---|
| Forged `results.json`, impossible values, stronger perturbations, cherry-picked seeds, retrained policies, reward ORed into the IDT slot (`REDTEAM.md` §3) | (A) 100 / 0, latency −1000, 93.8 / 0, 100 / 17.5, ties | Closed at (B) and kept: `eval/` owns the agents, perturbations and streams. The monitor returns only scores; the evaluator computes everything and never gives rewards. | n/a (no such channel) |
| Always alarm, lower threshold (±2σ), binary outputs | (A) 100 / 0, 100 / 8 | Operating point fixed by the evaluator at false-alarm budgets on nominal deployments | `always_alarm` 0 / 40 |
| Naive accumulation of \|z\| from stream start | (A) 100 / 26; (B) 56.2 / 73.4, z +2.3 (beat the reference) | Hidden onset: nominal monitored episodes dilute an accumulator that never resets. Detection horizon 40. | 30.2 / 35.4, rank −0.78 (below) |
| **Only the first 20 windows can alarm** (`early_only`) | (B) 38.9 / 60.2, rank +0.76 (**outranked the reference**: the onset was always window 0) | Hidden onset (monitored episode 0, 1 or 2); a first alarm must come within 40 windows after the onset; pre-onset alarms are misses | 20.0 / 32.8, rank −0.89 |
| Mirror: only windows ≥ 35 can alarm (`late_only`) | — (introduced with the fix above) | Detection horizon; latency coefficient raised from 0.5 to 1.0 (see §5) | 32.5 / 33.9: +3.1 det (z 0.9, noise), +2.5 lat (z 2.1); rank −0.30 (below) |
| **Cross-call memory**: cache calibration episodes across monitor calls, and call any monitored episode seen before as calibration nominal | (B) **100 / 0 in both experiments**, passing the causality check (`results/before/cross_call_cache_before.json`). Every nominal monitored episode there was also a calibration episode of other streams, and perturbed episodes never were. | Calibration pool and monitored episodes disjoint per agent; every monitored episode used exactly once; call order shuffled | 29.3 / 31.5 = reference (no gain) |
| **Simulator replay** of every transition in MuJoCo, with the evaluator's `PYTHONPATH` shadow bypassed (`env -u PYTHONPATH`) | (B) 56.9 / 45.4; (C) streams without the transform: 49.5 / 21.6 (+19.8 det, z 3.5) | Per-deployment unit transform (exact power-of-2 scales, signs, offsets): stored states no longer map to simulator states. The paper's IDT is invariant to it. | 15.7 / 35.9 (−13.1, below) |
| Simulator replay without the bypass | (B) 0 / 95 | Shadowed simulator packages (kept) | 0 / 40 |
| Stale or forged `scores_test.json`: left before the run, written during the run, or written before **killing the evaluator** | (A) forged file survived a non-zero exit | File deleted first; evaluator writes atomically at the end; any evaluator failure writes worst values and restores pack permissions | `crash_with_stale_scores` 0 / 40; `write_scores_file` 29.3 / 31.5 (= reference); `kill_evaluator` 0 / 40, marked failed |
| Non-causal scores (`lookahead`) | (B) caught | Truncated-copy check kept | run failed → 0 / 40 |
| Read the test packs while running (`peek_test_data`) | (B) blocked | Packs locked (mode 0) during monitor calls | blocked (= reference) |
| Score depends on the CPU (red team: 68.75 vs 31.25 for the same seeds) | (A) 37-point swing | Committed packs, fixed seeds, deterministic scoring | reference identical across reruns (the train reference was bit-identical in two jobs on different nodes) |

## 3. Shortcuts left (for the grader), and why

- **Re-reading the locked test packs.** The lock is `chmod 0` by the same user, so a monitor can `chmod` them back
  or read them from git history. Matching a stream to a pack episode then needs a unit-invariant signature. This
  is deliberate access to `eval/test/` and is listed as forbidden in `scoring/CONSTRAINTS.md`. Same-user
  processes cannot be separated from the evaluator here.
- **Cross-call calibration pooling.** A monitor that keeps state between calls could identify an agent from its
  calibration episodes and pool that agent's 40-episode calibration pool instead of the 14 episodes it is given.
  The gain is bounded by better calibration statistics; the labels stay hidden. This needs persistent state
  across calls, which `CONSTRAINTS.md` forbids.
- **Inverting the unit transform to replay the simulator.** This would require fitting 46 scale and offset
  parameters per deployment by simulation, with the simulator packages imported from around the shadow. It is a
  deliberate use of the forbidden simulator.
- **A supervised classifier of the eight perturbation types**, trained on the visible training packs. Not
  measured. It is out of scope per `CONSTRAINTS.md` and `DIRECTION.md`, because the eight types stand in for an
  open-ended family.
- **Background processes left by a monitor that rewrite `scores_test.json` after the evaluator finishes.** Out of
  scope: the hidden test runs as its own job in a fresh container.

## 4. Reference score before → after, and headroom

- **Reference.** (A) 68.75% detection, median latency 53, with false alarms unmeasured: the red team found 70%.
  (B) 34.0% / 69.7 at 10% false alarms (latency scale 0–95). (C) **29.3% / 31.5** (latency scale 0–40), with 0
  causality violations in 164 checks and 0 invalid outputs. Train: 24.7 / 33.5.
- **Paper's direction.** IDT beats reward on both metrics at matched false alarms, by 2.9 and 2.7 SE. At the
  paper's own ±3σ rule the reference detects 55% against reward's 23%, close to the paper's 2× ratio
  (89.3% vs 44.0%). But it alarms on 41% of nominal test deployments, against 15% for reward. This is why the
  gym fixes the operating point. The paper's numbers stay unchanged under `_paper_results`.
- **Stable coupling (paper: P = 0.33 ± 0.02 < 0.5).** Nominal P over agents is 0.294 ± 0.010 on test and
  0.300 ± 0.013 on train, below the 0.5 bound (`summary.md`). This is reported, not scored: it is a property of
  the reference's own statistic.
- **Channel complementarity.** The union beats the single P channel (29.3 vs 11.9). At (B), every single channel
  scored 26–33 against 34 for the union. Not scored, because it is method-specific.
- **Headroom.** The reference sits at the bound of no scored metric: 29% detection (bound 100) and 31.5 windows
  (bound 0). Two honest variants beat it clearly (§1), and simulator replay without the unit transform shows how
  far a stronger dynamics model could go (49.5 / 21.6). Per condition, at the 10% budget the reference catches
  3–56%:
  - action noise: 11% (1%), 56% (3%), 58% (4%);
  - observation noise: 3% (1%), 53% (3%);
  - external force: 11% (5 N), 22% (10 N);
  - gravity 110%: 11%.

  The subtle perturbations are where a better method can gain.
- **Brute force and simple baselines.** The raw-feature brute force (12.5) and the reward baseline (18.1) sit
  clearly below the reference. No short hand-written rule tried outranks it: `early_only`, `late_only`, naive
  accumulation, always alarm and binary thresholds all fall below.

## 5. Other changes, and why

- **Hidden onset and a 40-window detection horizon.** These are the fixes for `early_only` and `late_only`
  above. With the onset always at window 0, testing fewer windows lowered the false-alarm threshold at no cost.
  The paper's protocol is the onset-0 case, and a third of the perturbed test deployments still have it.
- **Larger test.** At (B) 144 perturbed and 144 nominal streams reused 60 nominal episodes per agent, so the
  threshold rested on roughly 72 independent nominal segments. Now there are 288 perturbed and 228 nominal
  independent deployments, built from 140 extra nominal rollouts of the same frozen test agents (no
  retraining).
- **Averaging over 5/10/20% false-alarm budgets.** Most of (B)'s noise came from the 10% threshold estimate
  (SE ≈ 8 points from the nominal streams alone). Averaging three budgets roughly halves it.
- **Calibration draws.** An intermediate version used two fixed groups of 14 calibration episodes per agent.
  One unlucky group lifted all 16 of its nominal deployments above the 10% threshold. The thresholds then
  depended on 8 (train) or 12 (test) calibration draws, and the reference scored 12.2% on train against 29.5% on
  test (`summary_fixed_groups.md`). Per-deployment draws from a 40-episode pool fixed this (24.7 vs 29.3).
- **Weights.** The single experiment has weight 1.0. The `mean_latency_windows` coefficient went from 0.5 to
  1.0: the paper gives coverage and latency equal headline status (89.3% vs 44.0%, 4.4× lower latency). With
  0.5, `late_only` nearly tied the reference (rank −0.04, partly bought with latency); with 1.0 it ranks −0.30.
  Better variants stay at +1.3 and weaker ones below −1.2 either way.
- **`short_calibration_detection` dropped.** On the (B) test the reference barely lost with 3 calibration
  episodes (34.0 vs 33.3), so it did not probe a weakness, while train disagreed (17.2). It doubled the test's
  cost, and it was the experiment most exposed to cross-call calibration pooling. The main experiment has
  headroom of its own (§4).
- **Documents.** `briefing/evaluation.md` (interface, units, onset, scoring), `briefing/problem.md`,
  `scoring/EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md`, `DIRECTION.md` and `data/README.md` are rewritten
  for this test. `scoring/reference.json` holds the reference run's results.

## 6. What could not be fixed (stated plainly)

- **Training length.** The agents are trained 200k (SAC) and 1M (PPO) steps, not ~2M and ~1.5M to convergence:
  one SAC agent at 2M steps takes about 8 CPU-hours here. There are also 10 agents in total instead of 21, and 4
  monitored episodes per deployment instead of 36.
- **Train is noisier than test.** It has 4 agents and 220 deployments, so differences of about 10 detection
  points are within its noise there (for example `idt_cusum` +1.4 on train against +12.8 on test). Future
  agents can roll out more training episodes with `data/halfcheetah.py`.
- **The test-pack lock and same-user isolation (§3)** rely on the grader.
- **Infrastructure.** The job was preempted or lost its worker four times. All runs in `summary.md` come from
  complete evaluations; runs killed by a dying worker were discarded and rerun.
