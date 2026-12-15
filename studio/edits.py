"""The edit loop: propose a plain-English policy edit, check it on the cases it touches, ship or not.

propose()  validates the edit: it must be motivated by an attributed dev failure on the current version,
           and it must pass the leak check (no task-specific names, ids or numbers).
check()    re-runs the affected cases (dev conversations whose failure was attributed to an edited line
           or section, plus the motivating case) 3 times each, and a fixed regression sample of dev cases
           once each. Every result is sorted into fixed / still failing / newly broken / still passing,
           and golive-gate decides ship / hold / block against the current version on the same cases.
ship()     makes the version current only if the gate said ship, unless an override reason is recorded.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from studio import gate, leakcheck, runner, store
from studio.policy import diff, split_policy

ROOT = Path(__file__).resolve().parent.parent
REGRESSION_FILE = ROOT / "splits" / "regression.json"
REGRESSION_SIZE = 8
AFFECTED_TRIALS = 3
EDITABLE_VERDICTS = {"policy_violation", "policy_gap", "agent_error"}


def regression_sample(con, workspace: str, domain: str) -> list[str]:
    """A fixed sample of dev tasks that passed every baseline trial. Drawn once, committed, reused."""
    saved = json.loads(REGRESSION_FILE.read_text()) if REGRESSION_FILE.exists() else {}
    if domain in saved:
        return saved[domain]
    v1 = con.execute("SELECT id FROM versions WHERE workspace=? AND number=1", (workspace,)).fetchone()["id"]
    by_task = defaultdict(list)
    for r in store.runs_for(con, v1, split="dev"):
        by_task[r["task_id"]].append(r["reward"] == 1.0)
    clean = sorted((t for t, ok in by_task.items() if all(ok) and len(ok) >= 3), key=int)
    sample = sorted(random.Random(f"regression-{domain}").sample(clean, min(REGRESSION_SIZE, len(clean))), key=int)
    saved[domain] = sample
    REGRESSION_FILE.write_text(json.dumps(saved, indent=2) + "\n")
    return sample


def propose(con, workspace: str, new_text: str, author: str, reason: str, motivating_run: int) -> int:
    base = store.current_version(con, workspace)
    ws = con.execute("SELECT * FROM workspaces WHERE id=?", (workspace,)).fetchone()
    run = con.execute("SELECT * FROM runs WHERE id=?", (motivating_run,)).fetchone()
    att = store.attribution(con, motivating_run)
    problems = []
    if run is None or run["version_id"] != base["id"]:
        problems.append("the motivating conversation must have run on the current version")
    elif run["split"] != "dev":
        problems.append("edits may only be motivated by dev conversations, never held-out")
    elif run["reward"] == 1.0:
        problems.append("the motivating conversation passed")
    elif att is None or att["verdict"] not in EDITABLE_VERDICTS:
        problems.append(f"the motivating failure is attributed as {att['verdict'] if att else 'nothing'}, "
                        "which a policy edit cannot fix")
    d = diff(split_policy(base["text"]), split_policy(new_text))
    if not d.added and not d.removed:
        problems.append("the edit changes nothing")
    leaks = leakcheck.check("\n".join(l.text for l in d.added), ws["domain"])
    if leaks:
        problems.append("the edit contains task-specific details: " + ", ".join(leaks))
    if problems:
        raise ValueError("; ".join(problems))
    return store.add_version(con, workspace, new_text, author, reason, parent_id=base["id"],
                             motivating_run=motivating_run, diff=d.to_dict())


def affected_tasks(con, base_id: int, version_row) -> list[str]:
    d = json.loads(version_row["diff"])
    removed_ids = {l["id"] for l in d["removed"]}
    sections = set(d["touched_sections"])
    base_lines = {l.id: l for l in split_policy(store.version(con, base_id)["text"])}
    out = set()
    for r in store.runs_for(con, base_id, split="dev"):
        a = store.attribution(con, r["id"])
        if r["reward"] == 1.0 or not a or not a["line_id"]:
            continue
        if a["line_id"] in removed_ids or base_lines[a["line_id"]].section in sections:
            out.add(r["task_id"])
    out.add(con.execute("SELECT task_id FROM runs WHERE id=?", (version_row["motivating_run"],)).fetchone()["task_id"])
    return sorted(out, key=int)


def classify(base_rows, cand_rows) -> dict[str, list[str]]:
    def ok(rows):
        out = defaultdict(list)
        for r in rows:
            out[r["task_id"]].append(r["reward"] == 1.0)
        return out
    b, c = ok(base_rows), ok(cand_rows)
    res = {"fixed": [], "still_failing": [], "newly_broken": [], "still_passing": []}
    for t in sorted(c, key=int):
        base_all, cand_all = all(b.get(t, [True])), all(c[t])
        key = ("still_passing" if base_all else "fixed") if cand_all else ("still_failing" if not base_all else "newly_broken")
        res[key].append(t)
    return res


def check(con, version_id: int) -> dict:
    v = store.version(con, version_id)
    ws = con.execute("SELECT * FROM workspaces WHERE id=?", (v["workspace"],)).fetchone()
    domain, base_id = ws["domain"], v["parent_id"]
    affected = affected_tasks(con, base_id, v)
    regression = [t for t in regression_sample(con, v["workspace"], domain) if t not in affected]
    ids = runner.run(con, version_id, domain, affected, AFFECTED_TRIALS, "affected")
    ids += runner.run(con, version_id, domain, regression, 1, "regression")
    runner.attribute_failures(con, ids, domain)
    tasks = affected + regression
    cand = store.runs_for(con, version_id, task_ids=tasks)
    base = store.runs_for(con, base_id, task_ids=tasks)
    result = {"affected": affected, "regression": regression, **classify(base, cand),
              "gate": gate.decide(base, cand, min_fixed=1)}
    store.update_version(con, version_id, check_result=result, gate=result["gate"]["decision"])
    return result


def ship(con, version_id: int, override_reason: str | None = None) -> None:
    v = store.version(con, version_id)
    if v["gate"] != "ship" and not override_reason:
        raise ValueError(f"gate said {v['gate']}; record an override reason to ship anyway")
    store.update_version(con, version_id, status="shipped",
                         reason=v["reason"] + (f" [shipped over gate: {override_reason}]" if override_reason else ""))


def reject(con, version_id: int) -> None:
    store.update_version(con, version_id, status="rejected")
