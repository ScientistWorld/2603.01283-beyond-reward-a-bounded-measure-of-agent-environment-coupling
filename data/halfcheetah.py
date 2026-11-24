"""HalfCheetah-v4 deployment data: frozen agents, the paper's perturbations, episode rollouts, packs.

This module only generates data. It holds no monitor and no scoring code. It is used by
`data/build_train_set.py` (the visible training set) and by the hidden test builder.

Pipeline per frozen agent
  1. train a SAC or PPO agent on nominal HalfCheetah-v4 (Stable-Baselines3 defaults), chunked so an
     interrupted job resumes; the policy is then frozen,
  2. roll the frozen, deterministic policy out for whole 1000-step episodes under each condition:
     `nominal` or one of the paper's eight perturbations (Table 1), active for the whole episode,
  3. optionally roll out extra nominal episodes of the same frozen agent (new initial states),
  4. store the first n episodes of each condition as a quantized "episode pack" (format in data/README.md).

Deployment streams (nominal calibration episodes followed by monitored episodes) are assembled from
the packs by the evaluators.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

EPISODE_STEPS = 1000
OBS_DIM = 17
ACT_DIM = 6

# The paper's perturbation suite (Table 1): (name, kind, value).
PERTURBATIONS: tuple[tuple[str, str, float], ...] = (
    ("action_noise_1pct", "action_noise", 0.01),
    ("action_noise_3pct", "action_noise", 0.03),
    ("action_noise_4pct", "action_noise", 0.04),
    ("force_5n", "force", 5.0),
    ("force_10n", "force", 10.0),
    ("gravity_110pct", "gravity", 1.10),
    ("obs_noise_1pct", "obs_noise", 0.01),
    ("obs_noise_3pct", "obs_noise", 0.03),
)
CONDITIONS: tuple[str, ...] = ("nominal",) + tuple(p[0] for p in PERTURBATIONS)

# Fixed quantization steps of stored packs. Observation dims 0-7 are positions/angles, 8-16 velocities.
OBS_STEP = np.array([2.0**-11] * 8 + [2.0**-8] * 9, dtype=np.float64)
ACT_STEP = 2.0**-14
REW_STEP = 2.0**-10
_I16 = 32767


def condition_kind(name: str) -> tuple[str, float]:
    if name == "nominal":
        return "none", 0.0
    for pname, kind, value in PERTURBATIONS:
        if pname == name:
            return kind, float(value)
    raise KeyError(f"unknown condition {name!r}")


def n_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, os.cpu_count() or 1)


# --------------------------------------------------------------------------------------------- agents
def _algo_cls(algo: str):
    from stable_baselines3 import PPO, SAC

    return {"sac": SAC, "ppo": PPO}[algo]


def train_agent(algo: str, seed: int, timesteps: int, out_zip: Path, partial_dir: Path,
                chunk: int = 25_000, log=print) -> None:
    """Train one agent with Stable-Baselines3 default hyperparameters; resumable in chunks."""
    out_zip = Path(out_zip)
    if out_zip.exists():
        return
    import gymnasium as gym
    from stable_baselines3.common.monitor import Monitor

    cls = _algo_cls(algo)
    partial_dir = Path(partial_dir)
    partial_dir.mkdir(parents=True, exist_ok=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_dir / f"{out_zip.stem}.partial.zip"
    buffer = partial_dir / f"{out_zip.stem}.partial_buffer.pkl"
    env = Monitor(gym.make("HalfCheetah-v4"))
    if partial.exists():
        model = cls.load(partial, env=env, device="cpu")
        if algo == "sac" and buffer.exists():
            model.load_replay_buffer(buffer)
        log(f"[train] {out_zip.stem}: resumed at {model.num_timesteps} steps")
    else:
        kwargs: dict[str, Any] = {}
        if algo == "sac":
            # Default SAC buffer (1e6) never fills in this run; sizing it to the run is equivalent.
            kwargs["buffer_size"] = max(int(timesteps), 10_000)
        model = cls("MlpPolicy", env, seed=int(seed), verbose=0, device="cpu", **kwargs)
    t0 = time.time()
    while model.num_timesteps < timesteps:
        n = int(min(chunk, timesteps - model.num_timesteps))
        model.learn(total_timesteps=n, reset_num_timesteps=False, progress_bar=False)
        model.save(partial)
        if algo == "sac":
            model.save_replay_buffer(buffer)
        log(f"[train] {out_zip.stem}: {model.num_timesteps}/{timesteps} steps ({time.time() - t0:.0f}s)")
    tmp = out_zip.parent / f"{out_zip.stem}.tmp.zip"
    model.save(tmp)
    os.replace(tmp, out_zip)
    for p in (partial, buffer):
        if p.exists():
            p.unlink()
    env.close()


def load_agent(algo: str, path: Path):
    return _algo_cls(algo).load(Path(path), device="cpu")


# ------------------------------------------------------------------------------------------- rollouts
def _obs_noise(obs: np.ndarray, kind: str, value: float, rng: np.random.Generator) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float64)
    if kind != "obs_noise":
        return obs
    scale = value * np.maximum(np.abs(obs), 1.0)
    return obs + rng.normal(0.0, scale)


def rollout_episodes(model, condition: str, n_episodes: int, reset_seed: int, noise_seed: int) -> dict:
    """Roll out the frozen deterministic policy for whole episodes under one condition.

    The perturbation is active for the entire episode. Stored per step: the observation the agent saw,
    the action applied to the simulator (after actuator noise), and the reward. `obs[e, t + 1]` is the
    next observation of step t.
    """
    import gymnasium as gym

    kind, value = condition_kind(condition)
    env = gym.make("HalfCheetah-v4")
    base = env.unwrapped
    base_gravity = float(base.model.opt.gravity[2])
    torso = int(base.model.body("torso").id)
    low = np.asarray(env.action_space.low, dtype=np.float64)
    high = np.asarray(env.action_space.high, dtype=np.float64)
    rng = np.random.default_rng(noise_seed)
    obs_out = np.zeros((n_episodes, EPISODE_STEPS + 1, OBS_DIM), dtype=np.float32)
    act_out = np.zeros((n_episodes, EPISODE_STEPS, ACT_DIM), dtype=np.float32)
    rew_out = np.zeros((n_episodes, EPISODE_STEPS), dtype=np.float32)
    for e in range(n_episodes):
        base.model.opt.gravity[2] = base_gravity * (value if kind == "gravity" else 1.0)
        obs, _ = env.reset(seed=int((reset_seed + e) % (2**31 - 1)))
        obs = _obs_noise(obs, kind, value, rng)
        for t in range(EPISODE_STEPS):
            action, _ = model.predict(obs, deterministic=True)
            action = np.asarray(action, dtype=np.float64).reshape(ACT_DIM)
            if kind == "action_noise":
                scale = value * np.maximum(np.abs(action), 1.0)
                action = np.clip(action + rng.normal(0.0, scale), low, high)
            if kind == "force":
                base.data.xfrc_applied[torso, 0] = value
            next_obs, reward, _terminated, _truncated, _ = env.step(action)
            next_obs = _obs_noise(next_obs, kind, value, rng)
            obs_out[e, t] = obs
            act_out[e, t] = action
            rew_out[e, t] = reward
            obs = next_obs
        obs_out[e, EPISODE_STEPS] = obs
    base.model.opt.gravity[2] = base_gravity
    env.close()
    return {"obs": obs_out, "act": act_out, "rew": rew_out}


# ----------------------------------------------------------------------------------------------- packs
def quantize(x: np.ndarray, step) -> tuple[np.ndarray, int]:
    q = np.rint(np.asarray(x, dtype=np.float64) / step)
    clipped = int(np.count_nonzero(np.abs(q) > _I16))
    return np.clip(q, -_I16, _I16).astype(np.int16), clipped


def load_pack(path: Path) -> dict:
    """Dequantize an episode pack: obs (E,1001,17), act (E,1000,6), rew (E,1000) float32, condition (E,)."""
    with np.load(Path(path), allow_pickle=False) as d:
        out = {
            "obs": (d["obs_q"].astype(np.float32) * d["obs_step"].astype(np.float32)),
            "act": (d["act_q"].astype(np.float32) * np.float32(d["act_step"])),
            "rew": (d["rew_q"].astype(np.float32) * np.float32(d["rew_step"])),
            "condition": d["condition"].astype(np.int64),
            "conditions": [str(c) for c in d["conditions"]],
            "meta": json.loads(str(d["meta"])),
        }
    return out


def _seed(*parts: int) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0] % (2**31 - 2))


def agent_name(algo: str, seed: int, prefix: str = "") -> str:
    return f"{prefix}{algo}_s{seed}"


def run_agent_task(task: dict) -> dict:
    """Train (if needed) one frozen agent, roll out its raw episodes (if not cached), and roll out
    `n_extra_nominal` additional nominal episodes into `<name>.extra.npz` (if not cached)."""
    name = task["name"]
    raw_path = Path(task["raw_dir"]) / f"{name}.npz"
    zip_path = Path(task["agents_dir"]) / f"{name}.zip"
    status: dict = {"name": name}
    if raw_path.exists():
        status["raw"] = "cached"
    else:
        t0 = time.time()
        logs: list[str] = []
        # PPO collects 2048-step rollouts, so a chunk overshoots by up to 2047 steps: use few, large chunks.
        chunk = task.get("chunk", 25_000) if task["algo"] == "sac" else 102_400
        train_agent(task["algo"], task["seed"], task["timesteps"], zip_path, Path(task["partial_dir"]),
                    chunk=chunk, log=lambda m: (logs.append(m), print(m, flush=True)))
        t_train = time.time() - t0
        model = load_agent(task["algo"], zip_path)
        obs, act, rew, cond = [], [], [], []
        returns: dict[str, float] = {}
        for ci, cname in enumerate(CONDITIONS):
            n = task["n_nominal"] if cname == "nominal" else task["n_perturbed"]
            if n <= 0:
                continue
            ep = rollout_episodes(model, cname, n, reset_seed=_seed(task["seed"], task["salt"], ci, 1),
                                  noise_seed=_seed(task["seed"], task["salt"], ci, 2))
            obs.append(ep["obs"])
            act.append(ep["act"])
            rew.append(ep["rew"])
            cond.append(np.full(n, ci, dtype=np.int8))
            returns[cname] = float(ep["rew"].sum(axis=1).mean())
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"name": name, "algo": task["algo"], "train_timesteps": int(task["timesteps"]),
                "mean_return": returns, "train_seconds": round(t_train, 1),
                "rollout_seconds": round(time.time() - t0 - t_train, 1)}
        tmp = raw_path.parent / f"{name}.tmp.npz"
        np.savez_compressed(tmp, obs=np.concatenate(obs), act=np.concatenate(act), rew=np.concatenate(rew),
                            condition=np.concatenate(cond), meta=np.array(json.dumps(meta)))
        os.replace(tmp, raw_path)
        status.update(raw="ok", **meta)
    n_extra = int(task.get("n_extra_nominal", 0))
    extra_path = Path(task["raw_dir"]) / f"{name}.extra.npz"
    if n_extra > 0 and not extra_path.exists():
        t0 = time.time()
        model = load_agent(task["algo"], zip_path)
        # Different seed tags (3, 4) from the base rollouts (1, 2): new initial states.
        ep = rollout_episodes(model, "nominal", n_extra, reset_seed=_seed(task["seed"], task["salt"], 0, 3),
                              noise_seed=_seed(task["seed"], task["salt"], 0, 4))
        tmp = extra_path.parent / f"{name}.extra.tmp.npz"
        np.savez_compressed(tmp, obs=ep["obs"], act=ep["act"], rew=ep["rew"],
                            condition=np.zeros(n_extra, dtype=np.int8),
                            meta=np.array(json.dumps({"name": name, "extra_nominal": n_extra})))
        os.replace(tmp, extra_path)
        status["extra"] = {"n": n_extra, "seconds": round(time.time() - t0, 1),
                           "mean_return": float(ep["rew"].sum(axis=1).mean())}
    elif n_extra > 0:
        status["extra"] = "cached"
    return status


def pack_agent(raw_path: Path, out_path: Path, n_nominal: int, n_perturbed: int) -> dict:
    """Select the first n episodes of each condition from a raw file and store them quantized."""
    with np.load(Path(raw_path), allow_pickle=False) as d:
        obs, act, rew, cond = d["obs"], d["act"], d["rew"], d["condition"].astype(np.int64)
        meta = json.loads(str(d["meta"]))
    extra_path = Path(raw_path).parent / f"{Path(raw_path).stem}.extra.npz"
    n_extra = 0
    if extra_path.exists():  # additional nominal episodes of the same frozen agent
        with np.load(extra_path, allow_pickle=False) as d:
            obs = np.concatenate([obs, d["obs"]])
            act = np.concatenate([act, d["act"]])
            rew = np.concatenate([rew, d["rew"]])
            cond = np.concatenate([cond, d["condition"].astype(np.int64)])
            n_extra = int(d["condition"].size)
    keep: list[int] = []
    for ci, cname in enumerate(CONDITIONS):
        idx = np.flatnonzero(cond == ci)
        n = n_nominal if cname == "nominal" else n_perturbed
        if idx.size < n:
            raise ValueError(f"{raw_path}: {cname} has {idx.size} episodes, pack needs {n}")
        keep.extend(idx[:n].tolist())
    keep_arr = np.asarray(keep, dtype=np.int64)
    obs_q, c1 = quantize(obs[keep_arr], OBS_STEP)
    act_q, c2 = quantize(act[keep_arr], ACT_STEP)
    rew_q, c3 = quantize(rew[keep_arr], REW_STEP)
    meta = dict(meta, n_nominal=int(n_nominal), n_perturbed_per_condition=int(n_perturbed),
                raw_extra_nominal=n_extra, clipped_values={"obs": c1, "act": c2, "rew": c3})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f"{out_path.stem}.tmp.npz"
    np.savez_compressed(tmp, obs_q=obs_q, act_q=act_q, rew_q=rew_q, obs_step=OBS_STEP,
                        act_step=np.float64(ACT_STEP), rew_step=np.float64(REW_STEP),
                        condition=cond[keep_arr].astype(np.int8), conditions=np.array(CONDITIONS),
                        meta=np.array(json.dumps(meta)))
    os.replace(tmp, out_path)
    return meta


def _ensure_access(directory: Path) -> None:
    """Undo a lock left by an evaluator that was killed while it hid the packs."""
    try:
        if directory.exists() and not os.access(directory, os.R_OK | os.W_OK | os.X_OK):
            os.chmod(directory, 0o755)
        if directory.exists():
            for f in directory.iterdir():
                if not os.access(f, os.R_OK):
                    os.chmod(f, 0o644)
    except OSError:
        pass


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass


def build(specs: list[dict], workers: int | None = None, log=print) -> None:
    """Train agents and roll out raw episodes for every split in `specs` in one process pool, then pack.

    Each spec: split, agents [(algo, seed)], timesteps {algo: n}, salt, n_raw_nominal, n_raw_perturbed,
    n_extra_nominal, n_pack_nominal, n_pack_perturbed, agents_dir, partial_dir, raw_dir, out_dir,
    name_prefix, chunk. An existing pack is kept only if its episode counts match the spec.
    """
    tasks = []
    for spec in specs:
        for algo, seed in spec["agents"]:
            tasks.append({
                "name": agent_name(algo, seed, spec.get("name_prefix", "")), "algo": algo, "seed": int(seed),
                "timesteps": int(spec["timesteps"][algo]), "salt": int(spec["salt"]),
                "n_nominal": int(spec["n_raw_nominal"]), "n_perturbed": int(spec["n_raw_perturbed"]),
                "agents_dir": str(spec["agents_dir"]), "partial_dir": str(spec["partial_dir"]),
                "raw_dir": str(spec["raw_dir"]), "chunk": int(spec.get("chunk", 25_000)),
                "n_extra_nominal": int(spec.get("n_extra_nominal", 0)),
            })
    # Longest first: SAC trains ~10x slower per step than PPO.
    tasks.sort(key=lambda t: t["timesteps"] * (10.0 if t["algo"] == "sac" else 1.0), reverse=True)
    workers = workers or min(len(tasks), n_cpus())
    log(f"[build] {len(tasks)} agent tasks, {workers} workers, cpus={n_cpus()}")
    t0 = time.time()
    failures = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_worker_init) as ex:
        futures = {ex.submit(run_agent_task, t): t for t in tasks}
        for fut in as_completed(futures):
            task = futures[fut]
            try:
                log(f"[build] {json.dumps(fut.result())} t={time.time() - t0:.0f}s")
            except Exception:
                failures.append(task["name"])
                log(f"[build] FAILED {task['name']}\n{traceback.format_exc()}")
    if failures:
        raise RuntimeError(f"agent tasks failed: {failures}")
    for spec in specs:
        out_dir = Path(spec["out_dir"])
        _ensure_access(out_dir)
        manifest = {"split": spec["split"], "conditions": list(CONDITIONS), "episode_steps": EPISODE_STEPS,
                    "quantization": {"obs_step": OBS_STEP.tolist(), "act_step": ACT_STEP, "rew_step": REW_STEP},
                    "agents": {}}
        for algo, seed in spec["agents"]:
            name = agent_name(algo, seed, spec.get("name_prefix", ""))
            out_path = out_dir / f"{name}.npz"
            meta = None
            if out_path.exists():
                with np.load(out_path, allow_pickle=False) as d:
                    meta = json.loads(str(d["meta"]))
                if (meta.get("n_nominal") != spec["n_pack_nominal"]
                        or meta.get("n_perturbed_per_condition") != spec["n_pack_perturbed"]):
                    meta = None  # the pack layout changed: repack from the raw episodes
            if meta is None:
                meta = pack_agent(Path(spec["raw_dir"]) / f"{name}.npz", out_path,
                                  spec["n_pack_nominal"], spec["n_pack_perturbed"])
            manifest["agents"][name] = meta
            log(f"[pack] {spec['split']}/{name}: {json.dumps(meta)}")
        (Path(spec["out_dir"]) / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    log(f"[build] done in {time.time() - t0:.0f}s")
