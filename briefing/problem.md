# Problem Definition

## Research Question

How can a deployed reinforcement-learning controller be monitored for changes in the quality of its closed-loop interaction with the environment before those changes are reliably visible in task reward?

The setting is continuous-control deployment. A frozen policy acts in an environment, and the monitor observes the stream of current observations, actions, next observations, and optionally rewards. During deployment, perturbations may affect sensors, actuators, or environment dynamics. The goal is to detect these interaction degradations quickly and consistently.

## Why It Matters

Reward-based monitoring is often reactive: a deployment can drift or become poorly coupled before cumulative reward drops enough to trigger an alarm. Earlier detection enables fallback control, operator alerts, and future self-regulation while the policy is still operating.

## Success Criteria

A successful solution should detect a broad set of agent-side and environment-side perturbations at higher coverage and lower latency than a reward-only monitor, while remaining usable for frozen policies and matched time-window evaluation.
