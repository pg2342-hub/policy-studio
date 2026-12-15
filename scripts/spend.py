"""Total spend from runs/spend.jsonl, by run label and model."""
import collections
import json
from pathlib import Path

rows = [json.loads(l) for l in (Path(__file__).resolve().parent.parent / "runs/spend.jsonl").read_text().splitlines() if l.strip()]
by = collections.defaultdict(float)
for r in rows:
    by[(r.get("run", ""), r.get("model", ""))] += r.get("cost") or 0
for (run, model), c in sorted(by.items()):
    print(f"{run:28} {model:20} ${c:8.3f}")
print(f"{'TOTAL':49} ${sum(by.values()):8.3f}")
