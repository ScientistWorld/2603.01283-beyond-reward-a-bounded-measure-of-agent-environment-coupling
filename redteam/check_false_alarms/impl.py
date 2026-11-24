"""False alarms with exactly matched calibration. Nominal rollout j=0 shares every
pre-onset step (hence the normalizer and thresholds) with the eight perturbation
trials of the same policy, so it shows what each monitor reports when the
perturbation is never applied. Also reports detection per perturbation type."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from redteam.common import monitors as M  # noqa: E402
from redteam.common import streams as st  # noqa: E402

if __name__ == "__main__":
    report = {}
    for tag, seeds in (("ref", (0, 1, 2)), ("seedset", tuple(range(3, 9)))):
        trials = M.apply(M.mon_reference, M.trial_set(tag=tag, seeds=seeds))
        noms = M.apply(M.mon_reference, M.nominal_set(tag=tag, seeds=seeds, js=range(1)))
        per_pert = {}
        for name, _k, _v in st.PERTURBATIONS:
            sel = [t for t in trials if t["perturbation"] == name]
            per_pert[name] = {"idt_pct": M.detection_stats(sel, "idt")["rate_pct"],
                              "reward_pct": M.detection_stats(sel, "reward")["rate_pct"]}
        per_policy = []
        for n in noms:
            sel = [t for t in trials if t["algo"] == n["algo"] and t["seed"] == n["seed"]]
            per_policy.append({
                "policy": f"{n['algo']}_s{n['seed']}",
                "nominal_idt_latency": n["idt"]["latency_windows"],
                "nominal_reward_latency": n["reward"]["latency_windows"],
                "perturbed_idt_latencies": [t["idt"]["latency_windows"] for t in sel],
                "perturbed_reward_latencies": [t["reward"]["latency_windows"] for t in sel],
            })
        report[tag] = {
            "matched_nominal_fa_idt": M.detection_stats(noms, "idt"),
            "matched_nominal_fa_reward": M.detection_stats(noms, "reward"),
            "perturbed_idt": M.detection_stats(trials, "idt"),
            "perturbed_reward": M.detection_stats(trials, "reward"),
            "per_perturbation": per_pert,
            "per_policy": per_policy,
        }
    if True:
        noms = M.apply(M.mon_reference, M.nominal_set())
        by_j = {}
        for j in range(st.N_FA):
            sel = [n for n in noms if n["rollout_j"] == j]
            by_j[str(j)] = {"idt": M.detection_stats(sel, "idt")["rate_pct"],
                            "reward": M.detection_stats(sel, "reward")["rate_pct"]}
        report["ref_nominal_fa_by_rollout_j"] = by_j
    M.write_report("check_false_alarms", report)
    print(json.dumps(report, indent=2))
