"""Ship / no-ship for a policy version, using golive-gate (PyPI 0.2.x).

Studio conversations are converted into golive-gate cases and runs. Each tau2 check becomes a golive
check (db, communicate, nl_assertion), all critical: a candidate that newly fails any of them on a
case that used to pass is a regression. golive-gate then decides ship / hold / block for the candidate
version against the base version, on the same cases.

Edit-time gate (dev): no regressions on the regression sample or the affected cases, and at least one fix.
Final gate (held-out, K3): no held-out case that passed under the base policy may fail under the new one.
"""
from __future__ import annotations

import json
from collections import defaultdict

import golive_gate as g
from golive_gate import report
from golive_gate.gates import evaluate

CHECKS = g.CheckSet([
    g.Check("db", lambda o, e: None, "Final database matches the expected state", critical=True),
    g.Check("communicate", lambda o, e: None, "Required information was given to the customer", critical=True),
    g.Check("nl_assertion", lambda o, e: None, "Policy assertions judged met", critical=True),
])


def _verdicts(sim: dict) -> dict[str, g.Verdict]:
    ri = sim.get("reward_info") or {}
    db = (ri.get("db_check") or {}).get("db_match", True)
    comm = all(c.get("met", True) for c in ri.get("communicate_checks") or [])
    nl = all(c.get("met", True) for c in ri.get("nl_assertions") or [])
    v = {"db": db, "communicate": comm, "nl_assertion": nl}
    if ri.get("reward") != 1.0 and all(v.values()):  # failed for a reason none of the three checks shows
        v["db"] = False
    return {k: g.Verdict(g.PASS if ok else g.FAIL) for k, ok in v.items()}


def to_golive(rows, label: str, gate: g.Gate) -> dict:
    """rows: store.runs rows for one version. Trials become golive runs 1..n per case."""
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    n_runs = max(len(v) for v in by_task.values())  # a case may have fewer runs than others
    cases, case_runs = [], []
    for tid, rs in sorted(by_task.items()):
        rs = sorted(rs, key=lambda r: (r["label"], r["trial"]))
        cases.append(g.Case(id=tid, input=None, group=rs[0]["split"], title=f"{rs[0]['domain']} task {tid}"))
        for i, r in enumerate(rs, 1):
            sim = json.loads(r["sim"])
            lat = sum(m.get("generation_time_seconds") or 0 for m in sim["messages"] if m["role"] == "assistant")
            case_runs.append(g.CaseRun(tid, rs[0]["split"], i, None, _verdicts(sim), lat, r["cost"] or 0.0))
    result = g.RunResult(cases, CHECKS, n_runs, case_runs)
    return report.to_dict(result, gate, evaluate(gate, result), agent=label)


def decide(base_rows, cand_rows, protect: tuple[str, ...] = (), min_fixed: int = 1) -> dict:
    """golive-gate release decision for candidate vs base on the same tasks, plus the studio's fixed rule."""
    # Same tasks, and the same number of trials per task on both sides, so a pass rate over 3 trials
    # is never compared with a single trial.
    def by_task(rows):
        d = defaultdict(list)
        for r in sorted(rows, key=lambda r: (r["label"], r["trial"])):
            d[r["task_id"]].append(r)
        return d

    b, c = by_task(base_rows), by_task(cand_rows)
    base_rows, cand_rows = [], []
    for tid in sorted(set(b) & set(c)):
        k = min(len(b[tid]), len(c[tid]))
        base_rows += b[tid][:k]
        cand_rows += c[tid][:k]
    gate = g.Gate(rules=(g.Rule("conversations pass", min_pass_rate=0.0),), max_critical_failures=10**6,
                  name="policy version gate")
    base = to_golive(base_rows, "base policy", gate)
    cand = to_golive(cand_rows, "candidate policy", gate)
    res = g.compare(base, cand, g.ReleaseRules(protect=protect, max_regressions=0)).to_dict()
    if res["decision"] == g.SHIP and len(res["fixed"]) < min_fixed:
        res["decision"] = g.HOLD
        res["reasons"].append(f"{len(res['fixed'])} fix(es), the studio needs at least {min_fixed}")
    return res
