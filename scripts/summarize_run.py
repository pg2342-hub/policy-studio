"""Summarize a tau2 results.json: pass^1 by split, and a failure category per failed conversation.

Categories come from tau2's own reward breakdown (which check failed), plus the action trace:
  infra            - simulation errored or hit max steps/errors, not a scored policy failure
  wrong_write      - DB mismatch and the agent made a write the expected actions don't contain
                     (wrong tool, wrong arguments, or a write that should not have happened)
  missing_write    - DB mismatch and an expected write never happened
  db_other         - DB mismatch not explained by the action diff
  communication    - DB right, but required information was not communicated (airline)
  nl_assertion     - DB right, but a policy assertion judged unmet (retail)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLIT = json.loads((ROOT / "splits/split.json").read_text())


WRITE_TOOLS = {
    "airline": {"book_reservation", "cancel_reservation", "send_certificate", "update_reservation_baggages",
                "update_reservation_flights", "update_reservation_passengers"},
    "retail": {"cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
               "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
               "return_delivered_order_items"},
}  # from tau2's tool registry (ToolType.WRITE)


def sig(name: str, args) -> tuple[str, str]:
    return name, json.dumps(args, sort_keys=True)


def categorize(sim: dict, domain: str) -> str:
    ri = sim["reward_info"] or {}
    if sim.get("termination_reason") not in ("user_stop", "agent_stop"):
        return "infra"
    if not (ri.get("db_check") or {}).get("db_match", True):
        writes = WRITE_TOOLS[domain]
        expected = {sig(c["action"]["name"], c["action"].get("arguments"))
                    for c in (ri.get("action_checks") or []) if c["action"]["name"] in writes}
        made = {sig(tc["name"], tc.get("arguments")) for m in sim["messages"] if m["role"] == "assistant"
                for tc in (m.get("tool_calls") or []) if tc["name"] in writes}
        if made - expected:
            return "wrong_write"
        if expected - made:
            return "missing_write"
        return "db_other"
    if any(not c.get("met", True) for c in (ri.get("communicate_checks") or [])):
        return "communication"
    if any(not c.get("met", True) for c in (ri.get("nl_assertions") or [])):
        return "nl_assertion"
    return "other"


def summarize(path: Path, domain: str) -> dict:
    sims = json.loads(path.read_text())["simulations"]
    split = SPLIT["domains"][domain]
    which = {t: "dev" for t in split["dev"]} | {t: "held_out" for t in split["held_out"]}
    out = {"dev": [], "held_out": []}
    for s in sims:
        out[which[str(s["task_id"])]].append(s)
    res = {}
    for part, ss in out.items():
        passed = [s for s in ss if (s["reward_info"] or {}).get("reward") == 1.0]
        fails = [s for s in ss if (s["reward_info"] or {}).get("reward") != 1.0]
        cats: dict[str, list[str]] = {}
        for s in fails:
            cats.setdefault(categorize(s, domain), []).append(str(s["task_id"]))
        res[part] = {"n": len(ss), "passed": len(passed), "pass1": round(len(passed) / len(ss), 3) if ss else None,
                     "failures": cats}
    return res


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1]), sys.argv[2]), indent=2))
