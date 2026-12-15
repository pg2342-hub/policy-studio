"""Split each domain's frozen 50-task subset (tau2 text-v1) into dev (25) and held-out (25).

Run once, commit the output, never regenerate. Policy edits may only be motivated by dev failures;
the headline before/after is reported on held-out.
"""
import json
import random
from pathlib import Path

SEED = 20261214
ROOT = Path(__file__).resolve().parent.parent
SUBSETS = ROOT / "vendor/tau2-bench/data/tau2/task_subsets"

out = {"seed": SEED, "source": "tau2-bench v2.0 frozen subsets (airline_50, retail_50)", "domains": {}}
for domain in ["airline", "retail"]:
    data = json.loads((SUBSETS / f"{domain}_50.json").read_text())
    ids = [str(i) for i in (data["task_ids"] if isinstance(data, dict) else data)]
    assert len(ids) == 50, (domain, len(ids))
    shuffled = ids[:]
    random.Random(f"{SEED}-{domain}").shuffle(shuffled)
    order = {t: n for n, t in enumerate(ids)}
    dev = sorted(shuffled[:25], key=order.get)
    held = sorted(shuffled[25:], key=order.get)
    out["domains"][domain] = {"dev": dev, "held_out": held}

(ROOT / "splits/split.json").write_text(json.dumps(out, indent=2) + "\n")
print({d: {k: len(v) for k, v in s.items()} for d, s in out["domains"].items()})
