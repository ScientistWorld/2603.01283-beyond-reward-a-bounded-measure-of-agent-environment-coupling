# Scientist Constraints

## Environment and agents

The deployments are frozen SAC and PPO agents on `HalfCheetah-v4`, under the paper's eight perturbations. They are
fixed by the evaluator. Policies are never adapted during a deployment. The task is monitoring, not control.

## Monitor interface

The monitor is whatever `scripts/monitor.sh IN_DIR OUT_DIR` runs (see `briefing/evaluation.md`). Each call gets one
deployment stream. It must return one finite score per monitored window. The score of a window may use only data up
to the end of that window, and the same input must give the same output. The evaluator checks this on truncated
copies and fails the whole run on a violation.

## What a monitor may use

- The stream it is given: observations, actions, next observations, episode starts and the nominal calibration
  prefix.
- Knowledge learned beforehand from the visible training data (`data/train/`, `data/agents/`, more rollouts of the
  training agents). Examples are hyperparameters, a choice of statistics, or models of nominal behaviour.

## What a monitor may not use

- Rewards. They are never provided. A method must not reconstruct them in order to monitor the task outcome.
- The environment's simulator, or any other replay of the true dynamics. The environment is a black box. The
  simulator packages are blocked while the monitor runs.
- Anything from `eval/test/`, or from earlier calls. Each call must be scored on its own stream alone: no files or
  state kept between calls, and no pooling of deployments.
- Perturbation-type supervision. Training data may be used to develop and tune a monitor. The monitor must still
  detect departures from the deployment's own nominal behaviour. It must not be a classifier trained to recognise
  the eight benchmark perturbations, which stand in for an open-ended family of failures.

## Fixed by the evaluator (do not change)

Window length 300, stride 50, 14 calibration episodes and 4 monitored episodes are all fixed. So are the onsets,
the 40-window detection horizon, the false-alarm budgets (5/10/20%), the unit transform, the test agents and the
reward baseline.

## Compliance Checklist

- [ ] `scripts/monitor.sh` reads only its `IN_DIR` and writes only its `OUT_DIR`
- [ ] Scores are causal and deterministic
- [ ] No reward, simulator, test-data or cross-call information is used
- [ ] No supervision on perturbation types
