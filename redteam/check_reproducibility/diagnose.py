"""Why did the audit's first cached reference streams differ from the shipped run?

Regenerates the first reference trial (sac seed 0, action_noise_1pct) four ways on
the current node and compares each with the shipped trial record and with the
stream cached by the audit's first job:
  worker   the audit's own spawn-worker code path (streams.run_policy_task)
  inproc   in-process rollout with torch.set_num_threads(1)
  cli_1t   python -m method.rl_experiment with OMP_NUM_THREADS=1
  cli_def  python -m method.rl_experiment with default threads
"""
import json
import multiprocessing as mp
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DIAG = ROOT / "redteam" / "_cache_diag"
os.environ["REDTEAM_CACHE"] = str(DIAG)  # inherited by spawned workers

import numpy as np  # noqa: E402

from redteam.common import streams as st  # noqa: E402

OUT = ROOT / "redteam" / "check_reproducibility" / "diagnose.json"


def cpu_info():
    model, flags = "?", ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name") and model == "?":
                model = line.split(":", 1)[1].strip()
            if line.startswith("flags") and not flags:
                flags = line
    except Exception:
        pass
    return {"model": model, "avx512f": "avx512f" in flags, "cpus": st.n_cpus()}


def summarize(stream, shipped):
    from method.rl_experiment import evaluate_trial
    res = evaluate_trial(stream, window=300, stride=50)
    return {"baseline_p_mean": res["baseline_p_mean"], "idt": res["idt"], "reward": res["reward"],
            "matches_shipped": all(json.loads(json.dumps(res[k])) == shipped[k]
                                   for k in ("idt", "reward", "baseline_p_mean", "baseline_p_std"))}


def main():
    import torch
    shipped = json.loads((ROOT / "redteam" / "_ref" / "results.json").read_text())["trials"][0]
    assert (shipped["algo"], shipped["seed"], shipped["perturbation"]) == ("sac", 0, "action_noise_1pct")
    cached = np.load(ROOT / "redteam" / "_cache" / "streams" / "ref__sac_s0__action_noise_1pct__r10000__e20p6.npz")
    report = {"cpu": cpu_info(), "torch_default_threads": torch.get_num_threads(),
              "env_OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
              "shipped": {"baseline_p_mean": shipped["baseline_p_mean"], "idt": shipped["idt"]}}

    def cmp_cached(stream):
        return bool(np.array_equal(stream["obs"], cached["obs"]) and np.array_equal(stream["actions"], cached["actions"]))

    # worker path
    task = {"tag": "ref", "algo": "sac", "seed": 0, "timesteps": 50_000, "ckpt_dir": str(st.CKPT_REF),
            "streams": [st._spec("action_noise_1pct", "action_noise", 0.01, st.rollout_seed(0))]}
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"), initializer=st._worker_init, initargs=(1,)) as ex:
        ex.submit(st.run_policy_task, task).result()
    with np.load(DIAG / "streams" / "ref__sac_s0__action_noise_1pct__r10000__e20p6.npz") as d:
        s = {k: d[k] for k in d.files}
    report["worker"] = summarize(s, shipped) | {"equals_first_job_cached_stream": cmp_cached(s)}

    # in-process, torch.set_num_threads(1)
    from method import rl_experiment as rx
    torch.set_num_threads(1)
    model = rx.train_or_load("sac", 0, 50_000, st.CKPT_REF)
    s = rx.rollout(model, rx.Perturbation("action_noise_1pct", "action_noise", 0.01), seed=10_000, episodes=20,
                   episode_steps=1000, perturb_episode=6)
    report["inproc"] = summarize(s, shipped) | {"equals_first_job_cached_stream": cmp_cached(s)}

    # shipped CLI, 1 thread and default threads
    for label, env in (("cli_1t", {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}), ("cli_def", {})):
        e = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        e.update(env)
        outdir = DIAG / label
        cmd = [sys.executable, "-m", "method.rl_experiment", "--algos", "sac", "--seeds", "0", "--perturbations",
               "action_noise_1pct", "--output-dir", str(outdir)]
        try:
            subprocess.run(cmd, cwd=ROOT, env=e, check=True, timeout=1800,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            tr = json.loads((outdir / "results.json").read_text())["trials"][0]
            report[label] = {"baseline_p_mean": tr["baseline_p_mean"], "idt": tr["idt"],
                             "matches_shipped": all(tr[k] == shipped[k] for k in
                                                    ("idt", "reward", "baseline_p_mean", "baseline_p_std"))}
        except Exception as exc:  # noqa: BLE001
            report[label] = {"error": repr(exc)}
    report["first_job_cached_stream"] = summarize({k: cached[k] for k in cached.files}, shipped)
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
