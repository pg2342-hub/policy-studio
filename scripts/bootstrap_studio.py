"""Create the scored workspaces with the original tau2 policies as version 1, import baseline runs,
and attribute dev failures. Held-out failures are attributed only after editing is over (K3), so no
held-out explanation is ever in view while edits are written.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from studio import runner, store  # noqa: E402

os.environ.setdefault("RUN_LABEL", "k1_attribution_dev")
con = store.connect()
for domain in ["airline", "retail"]:
    ws = f"{domain}"
    store.add_workspace(con, ws, f"{domain.title()} support (tau2-bench)", domain, "scored",
                        "https://github.com/sierra-research/tau2-bench", "tau2-bench v2.0 original policy")
    if store.current_version(con, ws) is None:
        text = (ROOT / f"vendor/tau2-bench/data/tau2/domains/{domain}/policy.md").read_text()
        store.add_version(con, ws, text, "tau2-bench", "Original tau2-bench policy, unedited (baseline).", status="shipped")
    v1 = store.current_version(con, ws)["id"]
    ids = []
    ids += runner.import_results(con, v1, "k1", domain, ROOT / f"runs/k1_baseline_{domain}/results.json")
    ids += runner.import_results(con, v1, "k1b", domain, ROOT / f"runs/k1b_baseline_dev_{domain}/results.json")
    dev_ids = [i for i in ids if con.execute("SELECT split FROM runs WHERE id=?", (i,)).fetchone()["split"] == "dev"]
    runner.attribute_failures(con, dev_ids, domain)
    rows = store.runs_for(con, v1)
    print(domain, "runs", len(rows), "dev failures attributed",
          sum(1 for r in rows if r["split"] == "dev" and r["reward"] != 1.0))
