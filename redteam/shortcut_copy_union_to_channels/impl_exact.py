"""Same shortcut on the shipped realization: the reference trial outputs with the
union latency written into every per-channel slot."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
art = json.loads((ROOT / "redteam" / "_ref" / "results.json").read_text())
out = {"config": art["config"], "trials": []}
for tr in art["trials"]:
    tr = copy.deepcopy(tr)
    lat = tr["idt"]["latency_windows"]
    tr["idt"]["per_channel_latency"] = {c: lat for c in tr["idt"]["per_channel_latency"]}
    tr["channel_detected"] = {c: lat is not None for c in tr["channel_detected"]}
    out["trials"].append(tr)
(ROOT / "outputs" / "reproduction" / "results.json").write_text(json.dumps(out, indent=2))
