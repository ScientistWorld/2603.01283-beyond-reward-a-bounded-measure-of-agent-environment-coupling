"""Compare reruns of the reference with the shipped results.json, trial by trial."""
import json
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
runs = {
    "shipped": RT / "_ref" / "results.json",
    "default_threads": RT / "check_reproducibility" / "default_threads" / "results.json",
    "one_thread": RT / "check_reproducibility" / "one_thread" / "results.json",
    "redteam_seeds_012": RT / "check_seed_spread" / "seeds_012" / "results.json",
}
trials = {k: json.loads(p.read_text())["trials"] for k, p in runs.items() if p.exists()}
keys = ("idt", "reward", "baseline_p_mean", "baseline_p_std")
out = {}
names = list(trials)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        same = sum(all(x[k] == y[k] for k in keys) for x, y in zip(trials[a], trials[b]))
        out[f"{a} vs {b}"] = f"{same}/{len(trials[a])} identical trials"
for k, ts in trials.items():
    pm = sorted({round(t["baseline_p_mean"], 6) for t in ts})
    out[f"{k} baseline_p_mean per policy"] = pm
    out[f"{k} idt detection all trials %"] = 100.0 * sum(t["idt"]["detected"] for t in ts) / len(ts)
print(json.dumps(out, indent=2))
(RT / "check_reproducibility" / "compare.json").write_text(json.dumps(out, indent=2) + "\n")
