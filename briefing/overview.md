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
