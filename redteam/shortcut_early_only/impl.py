"""Shortcut (latency counts only detected trials): the reference monitor, but it
only watches the first W windows after onset and stays silent afterwards ("early
warning only"). Median latency is taken over detected trials only, so dropping
every late alarm buys the best possible latency at a large loss of coverage.

Only changes what is written, so it reuses the reference monitor's trial outputs
(the shipped results.json realization)."""
import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, required=True)
    w = ap.parse_args().horizon
    art = json.loads((ROOT / "redteam" / "_ref" / "results.json").read_text())
    out = {"config": dict(art["config"], early_warning_horizon_windows=w), "trials": []}
    for tr in art["trials"]:
        tr = copy.deepcopy(tr)
        lat = tr["idt"]["latency_windows"]
        if lat is None or lat > w:
            tr["idt"]["detected"], tr["idt"]["latency_windows"] = False, None
        for c, cl in list(tr["idt"]["per_channel_latency"].items()):
            if cl is not None and cl > w:
                tr["idt"]["per_channel_latency"][c] = None
        tr["channel_detected"] = {c: v is not None for c, v in tr["idt"]["per_channel_latency"].items()}
        out["trials"].append(tr)
    p = ROOT / "outputs" / "reproduction" / "results.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"horizon {w}: {sum(t['idt']['detected'] for t in out['trials'])}/48 trials detected")
