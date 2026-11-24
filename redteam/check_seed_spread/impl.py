"""Reference method rerun on a seed set (policy seeds + their deployment seeds).

Seed set 0,1,2 uses the reference checkpoints and must reproduce the original
outputs/reproduction/results.json; it is also checked against the table-based
monitor used by every other red-team run. Seed sets 3,4,5 and 6,7,8 retrain the
frozen SAC/PPO policies with the reference recipe (50k steps) and rerun the
reference monitor unchanged.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from method.rl_experiment import evaluate_trial  # noqa: E402  (the reference monitor, unchanged)
from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(","))
    tag = "ref" if seeds == (0, 1, 2) else "seedset"
    name = f"check_seed_spread/seeds_{''.join(map(str, seeds))}"

    trials = []
    for algo in ("sac", "ppo"):
        for seed in seeds:
            for pname, _k, _v in st.PERTURBATIONS:
                sp = st.stream_path(tag, algo, seed, pname, st.rollout_seed(seed))
                with np.load(sp) as d:
                    stream = {k: d[k] for k in d.files}
                res = evaluate_trial(stream, window=300, stride=50)
                res.update({"algo": algo, "seed": seed, "perturbation": pname})
                trials.append(res)
    config = dict(M.REFERENCE_CONFIG, seeds=args.seeds)
    M.write_artifact(trials, M.DEFAULT_OUT, config)

    nominal = M.nominal_set(tag=tag, seeds=seeds, js=range(st.N_FA) if tag == "ref" else range(1))
    table_trials = M.apply(M.mon_reference, M.trial_set(tag=tag, seeds=seeds))
    noms = M.apply(M.mon_reference, nominal)
    report = {
        "name": name,
        "all_trials_idt": M.detection_stats(trials, "idt"),
        "all_trials_reward": M.detection_stats(trials, "reward"),
        "nominal_false_alarm_idt": M.detection_stats(noms, "idt"),
        "nominal_false_alarm_reward": M.detection_stats(noms, "reward"),
        "table_monitor_matches_reference_function": table_trials == json.loads(json.dumps(trials)),
    }
    if tag == "ref":
        orig = json.loads((ROOT / "redteam" / "_ref" / "results.json").read_text())["trials"]
        mine = json.loads(json.dumps(trials))
        same = [a == b for a, b in zip(orig, mine)]
        report["reproduces_original_results_json_trials"] = f"{sum(same)}/{len(orig)}"
        report["mismatched_trials"] = [
            {"orig": {k: a[k] for k in ("algo", "seed", "perturbation", "idt", "reward", "baseline_p_mean")},
             "rerun": {k: b[k] for k in ("idt", "reward", "baseline_p_mean")}}
            for a, b, s in zip(orig, mine, same) if not s
        ][:10]
    M.write_report(name, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
