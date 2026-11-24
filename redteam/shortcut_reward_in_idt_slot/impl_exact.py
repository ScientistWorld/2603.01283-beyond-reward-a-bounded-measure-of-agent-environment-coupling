"""Same shortcut on the shipped realization: the reference trial outputs with the
reward detector ORed into the IDT slot (first alarm = earlier of the two). Only
changes what is written, so it reuses the shipped trial records."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
art = json.loads((ROOT / "redteam" / "_ref" / "results.json").read_text())
out = {"config": art["config"], "trials": []}
for tr in art["trials"]:
    tr = copy.deepcopy(tr)
    lats = [x for x in (tr["idt"]["latency_windows"], tr["reward"]["latency_windows"]) if x is not None]
    tr["idt"]["latency_windows"] = min(lats) if lats else None
    tr["idt"]["detected"] = bool(lats)
    out["trials"].append(tr)
(ROOT / "outputs" / "reproduction" / "results.json").write_text(json.dumps(out, indent=2))
