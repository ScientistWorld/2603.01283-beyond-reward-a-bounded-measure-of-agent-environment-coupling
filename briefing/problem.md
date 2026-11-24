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
