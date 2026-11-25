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
