"""Run tau2 conversations for a policy version and import them into the store."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from studio import store
from studio.attribute import attribute
from studio.policy import split_policy

ROOT = Path(__file__).resolve().parent.parent
SPLIT = json.loads((ROOT / "splits/split.json").read_text())
sys.path.insert(0, str(ROOT / "scripts"))
from cost import message_cost  # noqa: E402
from summarize_run import categorize  # noqa: E402


def split_of(domain: str, task_id: str) -> str:
    return "dev" if str(task_id) in SPLIT["domains"][domain]["dev"] else "held_out"


def sim_cost(sim: dict) -> float:
    return sum(message_cost(m["role"], m["raw_data"].get("usage", {})) for m in sim["messages"]
               if m["role"] in ("assistant", "user") and m.get("raw_data"))


def import_results(con, version_id: int, label: str, domain: str, results_path: Path) -> list[int]:
    """Import a tau2 results.json. Refuses conversations that ran with a different policy text."""
    v = store.version(con, version_id)
    data = json.loads(results_path.read_text())
    tasks = {str(t["id"]): t for t in data["tasks"]}
    ids = []
    for sim in data["simulations"]:
        if sim.get("policy") != v["text"]:
            raise ValueError(f"{results_path}: task {sim['task_id']} ran with a different policy than version {version_id}")
        tid = str(sim["task_id"])
        cat = "pass" if (sim.get("reward_info") or {}).get("reward") == 1.0 else categorize(sim, domain)
        ids.append(store.add_run(con, version_id, label, domain, split_of(domain, tid), sim, tasks[tid], cat, sim_cost(sim)))
    return ids


def run(con, version_id: int, domain: str, task_ids: list[str], trials: int, label: str, seed: int = 300,
        concurrency: int = 4) -> list[int]:
    """Run tasks under a version's policy with tau2 (all-Claude wrapper), then import."""
    v = store.version(con, version_id)
    pol_dir = ROOT / "runs" / "policies"
    pol_dir.mkdir(parents=True, exist_ok=True)
    pol_file = pol_dir / f"{v['workspace']}_v{v['number']}.md"
    pol_file.write_text(v["text"])
    out = ROOT / "runs" / "studio" / f"{v['workspace']}_v{v['number']}_{label}"
    env = os.environ | {"POLICY_FILE": str(pol_file), "RUN_LABEL": f"{v['workspace']}_v{v['number']}_{label}"}
    cmd = [sys.executable, str(ROOT / "scripts/run_tau2.py"), "--domain", domain, "--task-ids", *task_ids,
           "--num-trials", str(trials), "--seed", str(seed), "--max-concurrency", str(concurrency),
           "--auto-resume", "--save-to", str(out)]
    with open(str(out) + ".log", "w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return import_results(con, version_id, label, domain, out / "results.json")


def attribute_failures(con, run_ids: list[int], domain: str) -> None:
    """Attribute every failed conversation that does not already have an attribution."""
    for rid in run_ids:
        r = con.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
        if r["reward"] == 1.0 or store.attribution(con, rid):
            continue
        sim = json.loads(r["sim"])
        a = attribute(sim, json.loads(r["task"]), domain, split_policy(sim["policy"]))
        store.add_attribution(con, rid, a)
