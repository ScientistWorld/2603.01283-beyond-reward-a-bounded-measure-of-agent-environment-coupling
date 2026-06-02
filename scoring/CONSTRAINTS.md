# Scientist Constraints

## Environment

Use `HalfCheetah-v4` with the provided perturbation families: action noise, observation noise, gravity increase, and torso external force. Changing to a different environment or adding easier perturbations changes the scientific problem.

## Policy Setting

Evaluate frozen SAC and PPO-style continuous-control policies. A scientist may improve training stability or monitoring, but online adaptation of policy weights during the evaluated perturbation trial is not allowed because the paper evaluates deployment monitoring of frozen agents.

## Evaluation Protocol

Keep the calibration-before-perturbation structure, 300-step windows, 50-step stride, and `±3σ` thresholding unless a new method is explicitly scored as an additional ablation. The main score must remain comparable to `scoring/reference.json`.

## Data and Rewards

Do not train or tune on post-perturbation labels from the evaluation trials. A method reported as reward-free must not use reward values for detection, threshold calibration, or channel selection.

## Compliance Checklist

- [ ] Evaluation uses `HalfCheetah-v4`
- [ ] Perturbation families match the provided benchmark
- [ ] Policies are frozen during monitored trials
- [ ] Main comparison uses 300-step windows and 50-step stride
- [ ] Main comparison uses pre-perturbation calibration only
- [ ] Reward-free methods do not read reward values for detection
