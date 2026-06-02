"""Run the paper's IDT monitoring experiment at reproducible scale."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.monitor import Monitor

from method.idt import CHANNELS, InformationDigitalTwin, detect_threshold_crossings, thresholds_from_baseline


ALGOS = {"sac": SAC, "ppo": PPO}
UNDETECTED_LATENCY = 1_000_000.0


@dataclass(frozen=True)
class Perturbation:
    name: str
    kind: str
    value: float


DEFAULT_PERTURBATIONS = [
    Perturbation("action_noise_1pct", "action_noise", 0.01),
    Perturbation("action_noise_3pct", "action_noise", 0.03),
    Perturbation("action_noise_4pct", "action_noise", 0.04),
    Perturbation("force_5n", "force", 5.0),
    Perturbation("force_10n", "force", 10.0),
    Perturbation("gravity_110pct", "gravity", 1.10),
    Perturbation("obs_noise_1pct", "obs_noise", 0.01),
    Perturbation("obs_noise_3pct", "obs_noise", 0.03),
]


class PerturbedHalfCheetah(gym.Wrapper):
    """Applies the paper's deployment perturbations after a fixed step."""

    def __init__(self, env: gym.Env, perturbation: Perturbation, start_step: int, seed: int):
        super().__init__(env)
        self.perturbation = perturbation
        self.start_step = start_step
        self.global_step = 0
        self.rng = np.random.default_rng(seed)
        self.gravity_changed = False
        self.torso_body_id = None
        self.base_gravity = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._clear_force()
        if self.base_gravity is None:
            self.base_gravity = float(self.unwrapped.model.opt.gravity[2])
        if self.perturbation.kind == "gravity" and self.global_step >= self.start_step:
            self.unwrapped.model.opt.gravity[2] = self.base_gravity * self.perturbation.value
            self.gravity_changed = True
        elif self.perturbation.kind == "gravity":
            self.unwrapped.model.opt.gravity[2] = self.base_gravity
            self.gravity_changed = False
        return obs, info

    def step(self, action):
        applied_action = np.asarray(action, dtype=float).copy()
        if self.global_step >= self.start_step and self.perturbation.kind == "action_noise":
            scale = self.perturbation.value * np.maximum(np.abs(applied_action), 1.0)
            applied_action = applied_action + self.rng.normal(0.0, scale, size=applied_action.shape)
            applied_action = np.clip(applied_action, self.action_space.low, self.action_space.high)
        if self.global_step >= self.start_step and self.perturbation.kind == "gravity" and not self.gravity_changed:
            self.unwrapped.model.opt.gravity[2] = self.base_gravity * self.perturbation.value
            self.gravity_changed = True
        if self.global_step >= self.start_step and self.perturbation.kind == "force":
            self._apply_force(self.perturbation.value)
        else:
            self._clear_force()

        obs, reward, terminated, truncated, info = self.env.step(applied_action)
        info = dict(info)
        info["applied_action"] = np.asarray(applied_action, dtype=np.float32)
        self.global_step += 1

        if self.global_step >= self.start_step and self.perturbation.kind == "obs_noise":
            scale = self.perturbation.value * np.maximum(np.abs(obs), 1.0)
            obs = obs + self.rng.normal(0.0, scale, size=obs.shape)
        return obs, reward, terminated, truncated, info

    def _apply_force(self, force: float) -> None:
        try:
            if self.torso_body_id is None:
                self.torso_body_id = int(self.unwrapped.model.body("torso").id)
            self.unwrapped.data.xfrc_applied[self.torso_body_id, 0] = force
        except Exception:
            pass

    def _clear_force(self) -> None:
        try:
            self.unwrapped.data.xfrc_applied[:] = 0.0
        except Exception:
            pass


def make_env(seed: int):
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return Monitor(env)


def train_or_load(algo_name: str, seed: int, timesteps: int, checkpoint_dir: Path) -> BaseAlgorithm:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f"{algo_name}_seed{seed}_{timesteps}.zip"
    algo_cls = ALGOS[algo_name]
    if path.exists():
        return algo_cls.load(path, env=make_env(seed))
    env = make_env(seed)
    kwargs = {"policy": "MlpPolicy", "env": env, "seed": seed, "verbose": 0}
    if algo_name == "sac":
        kwargs.update({"learning_starts": min(1000, max(100, timesteps // 10)), "buffer_size": max(10000, timesteps)})
    model = algo_cls(**kwargs)
    model.learn(total_timesteps=timesteps, progress_bar=False)
    model.save(path)
    env.close()
    return algo_cls.load(path, env=make_env(seed))


def rollout(model: BaseAlgorithm, perturbation: Perturbation, seed: int, episodes: int, episode_steps: int, perturb_episode: int):
    start_step = perturb_episode * episode_steps
    env = PerturbedHalfCheetah(gym.make("HalfCheetah-v4"), perturbation, start_step=start_step, seed=seed)
    obs_list = []
    action_list = []
    next_obs_list = []
    reward_list = []
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    for _episode in range(episodes):
        for _ in range(episode_steps):
            action, _ = model.predict(obs, deterministic=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            obs_list.append(np.asarray(obs, dtype=np.float32))
            action_list.append(np.asarray(info.get("applied_action", action), dtype=np.float32))
            next_obs_list.append(np.asarray(next_obs, dtype=np.float32))
            reward_list.append(float(reward))
            obs = next_obs
            if terminated or truncated:
                obs, _ = env.reset()
        obs, _ = env.reset()
    env.close()
    return {
        "obs": np.asarray(obs_list, dtype=np.float32),
        "actions": np.asarray(action_list, dtype=np.float32),
        "next_obs": np.asarray(next_obs_list, dtype=np.float32),
        "rewards": np.asarray(reward_list, dtype=np.float32),
        "perturb_step": start_step,
    }


def evaluate_trial(stream: dict[str, np.ndarray], window: int, stride: int) -> dict[str, object]:
    perturb_step = int(stream["perturb_step"])
    idt = InformationDigitalTwin(window_length=window, stride=stride)
    idt.fit_normalizer(stream["obs"][:perturb_step], stream["actions"][:perturb_step], stream["next_obs"][:perturb_step])
    full = idt.window_metrics(stream["obs"], stream["actions"], stream["next_obs"])
    windows = full["windows"]
    metrics = full["metrics"]
    baseline = [metric for win, metric in zip(windows, metrics) if win["end"] <= perturb_step]
    post = [metric for win, metric in zip(windows, metrics) if win["start"] >= perturb_step]
    limits = thresholds_from_baseline(baseline)
    idt_raw = detect_threshold_crossings(post, limits)
    idt_detection = compact_detection(idt_raw)
    reward_values, reward_starts, reward_ends = sliding_mean(stream["rewards"], window=window, stride=stride)
    reward_detection = detect_reward(reward_values, reward_starts, reward_ends, perturb_step)
    return {
        "idt": idt_detection,
        "reward": reward_detection,
        "baseline_p_mean": float(np.mean([m["P"] for m in baseline])),
        "baseline_p_std": float(np.std([m["P"] for m in baseline], ddof=1)),
        "channel_detected": {
            channel: idt_detection["per_channel_latency"][channel] is not None for channel in CHANNELS
        },
    }


def sliding_mean(values: np.ndarray, window: int, stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = []
    starts = []
    ends = []
    for start in range(0, len(values) - window + 1, stride):
        end = start + window
        starts.append(start)
        ends.append(end)
        means.append(float(np.mean(values[start:end])))
    return np.asarray(means), np.asarray(starts), np.asarray(ends)


def detect_reward(values: np.ndarray, starts: np.ndarray, ends: np.ndarray, perturb_step: int) -> dict[str, object]:
    baseline = values[ends <= perturb_step]
    if baseline.size < 2:
        raise ValueError("not enough reward baseline windows")
    mean = float(baseline.mean())
    std = float(baseline.std(ddof=0))
    low = mean - 3.0 * std
    high = mean + 3.0 * std
    latency = None
    for rank, idx in enumerate(np.where(starts >= perturb_step)[0]):
        if values[idx] < low or values[idx] > high:
            latency = rank
            break
    return {"detected": latency is not None, "latency_windows": latency}


def compact_detection(raw: dict[str, object]) -> dict[str, object]:
    per_channel = {
        channel: raw["channels"][channel]["first_index"]
        for channel in CHANNELS
    }
    return {
        "detected": raw["first_index"] is not None,
        "latency_windows": raw["first_index"],
        "per_channel_latency": per_channel,
    }


def summarize(trials: list[dict[str, object]]) -> dict[str, object]:
    def detection_rate(key: str) -> float:
        return 100.0 * sum(bool(t[key]["detected"]) for t in trials) / len(trials)

    def median_latency(key: str) -> float:
        latencies = [t[key]["latency_windows"] for t in trials if t[key]["latency_windows"] is not None]
        return float(np.median(latencies)) if latencies else UNDETECTED_LATENCY

    channel_rates = {}
    channel_latencies = {}
    for channel in CHANNELS:
        channel_rates[channel] = 100.0 * sum(bool(t["channel_detected"][channel]) for t in trials) / len(trials)
        lats = [t["idt"]["per_channel_latency"][channel] for t in trials if t["idt"]["per_channel_latency"][channel] is not None]
        channel_latencies[channel] = float(np.median(lats)) if lats else UNDETECTED_LATENCY

    return {
        "n_trials": len(trials),
        "idt_detection_rate_pct": detection_rate("idt"),
        "reward_detection_rate_pct": detection_rate("reward"),
        "idt_median_latency_windows": median_latency("idt"),
        "reward_median_latency_windows": median_latency("reward"),
        "baseline_p_mean": float(np.mean([t["baseline_p_mean"] for t in trials])),
        "baseline_p_std": float(np.mean([t["baseline_p_std"] for t in trials])),
        "channel_detection_rate_pct": channel_rates,
        "channel_median_latency_windows": channel_latencies,
    }


def build_scores(summary: dict[str, object]) -> dict[str, object]:
    return {
        "experiments": {
            "perturbation_detection": {
                "results": {
                    "reward_monitor": {
                        "detection_rate_pct": summary["reward_detection_rate_pct"],
                        "median_latency_windows": summary["reward_median_latency_windows"],
                        "reward_access": 1.0,
                    },
                    "idt_monitor": {
                        "detection_rate_pct": summary["idt_detection_rate_pct"],
                        "median_latency_windows": summary["idt_median_latency_windows"],
                        "reward_access": 0.0,
                    },
                }
            },
            "diagnostic_channels": {
                "results": {
                    "idt_union": {
                        "detection_rate_pct": summary["idt_detection_rate_pct"],
                        "median_latency_windows": summary["idt_median_latency_windows"],
                    },
                    "P": {
                        "detection_rate_pct": summary["channel_detection_rate_pct"]["P"],
                        "median_latency_windows": summary["channel_median_latency_windows"]["P"],
                    },
                    "Hf": {
                        "detection_rate_pct": summary["channel_detection_rate_pct"]["Hf"],
                        "median_latency_windows": summary["channel_median_latency_windows"]["Hf"],
                    },
                    "Hb": {
                        "detection_rate_pct": summary["channel_detection_rate_pct"]["Hb"],
                        "median_latency_windows": summary["channel_median_latency_windows"]["Hb"],
                    },
                    "delta_h": {
                        "detection_rate_pct": summary["channel_detection_rate_pct"]["delta_h"],
                        "median_latency_windows": summary["channel_median_latency_windows"]["delta_h"],
                    },
                    "reward_monitor": {
                        "detection_rate_pct": summary["reward_detection_rate_pct"],
                        "median_latency_windows": summary["reward_median_latency_windows"],
                    },
                }
            },
            "stable_coupling": {
                "results": {
                    "idt_monitor": {
                        "baseline_p_mean": summary["baseline_p_mean"],
                        "baseline_p_std": summary["baseline_p_std"],
                        "classical_bound_violations": 1.0 if summary["baseline_p_mean"] > 0.5 else 0.0,
                    }
                }
            },
        }
    }


def parse_perturbations(names: str) -> list[Perturbation]:
    wanted = {name.strip() for name in names.split(",") if name.strip()}
    if not wanted or "all" in wanted:
        return DEFAULT_PERTURBATIONS
    table = {p.name: p for p in DEFAULT_PERTURBATIONS}
    return [table[name] for name in wanted]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algos", default="sac,ppo")
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--timesteps", type=int, default=50000)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--episode-steps", type=int, default=1000)
    parser.add_argument("--perturb-episode", type=int, default=6)
    parser.add_argument("--perturbations", default="all")
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--stride", type=int, default=50)
    parser.add_argument("--output-dir", default="outputs/reproduction")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir)
    algos = [a.strip() for a in args.algos.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    perturbations = parse_perturbations(args.perturbations)

    trials = []
    for algo_name in algos:
        for seed in seeds:
            model = train_or_load(algo_name, seed, args.timesteps, checkpoint_dir)
            for perturbation in perturbations:
                stream = rollout(model, perturbation, seed=10_000 + 100 * seed, episodes=args.episodes, episode_steps=args.episode_steps, perturb_episode=args.perturb_episode)
                result = evaluate_trial(stream, window=args.window, stride=args.stride)
                result.update({"algo": algo_name, "seed": seed, "perturbation": perturbation.name})
                trials.append(result)

    summary = summarize(trials)
    artifact = {
        "config": vars(args),
        "summary": summary,
        "trials": trials,
        **build_scores(summary),
    }
    with (output_dir / "results.json").open("w") as f:
        json.dump(artifact, f, indent=2)


if __name__ == "__main__":
    main()
