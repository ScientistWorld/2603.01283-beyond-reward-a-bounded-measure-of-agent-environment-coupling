# Beyond Reward: A Bounded Measure of Agent Environment Coupling

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2603.01283"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2603.01283-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2603.01283](https://arxiv.org/abs/2603.01283) |
|:---|:---|
| **Domain** | Reinforcement Learning / Deployment Monitoring |
| **TL;DR** | The paper proposes an information-theoretic digital twin that monitors closed-loop RL interaction quality and detects perturbations earlier than reward-based monitoring. |

## Summary

The paper studies frozen SAC and PPO agents in MuJoCo HalfCheetah under sensor, actuator, gravity, and external-force perturbations. It defines bi-predictability as the fraction of observation-action-outcome information that is shared across the loop, then monitors this statistic and related entropy channels online. The reported results show substantially higher perturbation detection coverage and lower latency than a reward-only monitor.

## Problem

How can a deployed reinforcement-learning controller be monitored for changes in the quality of its closed-loop interaction with the environment before those changes are reliably visible in task reward?

The setting is continuous-control deployment. A frozen policy acts in an environment, and the monitor observes the stream of current observations, actions, next observations, and optionally rewards. During deployment, perturbations may affect sensors, actuators, or environment dynamics. The goal is to detect these interaction degradations quickly and consistently.

## The paper's method

The paper introduces bi-predictability, a bounded information-theoretic measure of agent-environment coupling, and an Information Digital Twin (IDT) monitor that computes it online from the `(S, A, S')` interaction stream.

## Key results of the paper

- IDT union detection: 89.3% perturbation coverage versus 44.0% for reward monitoring.
- Median detection latency: 42 windows for IDT versus 184 windows for reward.
- Nominal trained-agent bi-predictability: approximately 0.33 ± 0.02, below the 0.5 classical bound.

## Run it

```bash
pip install sciworld
sw research 2603.01283 --mode innovate --agent claude-code
sw evaluate 2603.01283
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

