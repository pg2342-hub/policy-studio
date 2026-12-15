"""Cost and latency per conversation from a tau2 results.json, priced from recorded token usage.

tau2 leaves agent_cost empty for these models, so cost is computed here from raw usage.
Prices: $/MTok (input, output, cache read, 5-minute cache write). Judge calls are not in results.json
and are reported separately.
"""
import json
import statistics
import sys

PRICES = {
    "assistant": (4.0, 20.0, 0.40, 5.0),  # agent: claude-opus-5-5
    "user": (2.0, 10.0, 0.20, 2.5),  # user simulator: claude-sonnet-5-5
}


def message_cost(role: str, usage: dict) -> float:
    inp, out, c_read, c_write = PRICES[role]
    read = usage.get("cache_read_input_tokens") or 0
    write = usage.get("cache_creation_input_tokens") or 0
    plain = (usage.get("prompt_tokens") or 0) - read - write
    return (plain * inp + read * c_read + write * c_write + (usage.get("completion_tokens") or 0) * out) / 1e6


def summarize(path: str) -> dict:
    sims = json.load(open(path))["simulations"]
    rows, lat = [], []
    for s in sims:
        cost = {"agent": 0.0, "user": 0.0}
        for m in s["messages"]:
            if m["role"] in PRICES and m.get("raw_data"):
                cost["agent" if m["role"] == "assistant" else "user"] += message_cost(m["role"], m["raw_data"].get("usage", {}))
                if m["role"] == "assistant" and m.get("generation_time_seconds"):
                    lat.append(m["generation_time_seconds"])
        rows.append({"task_id": s["task_id"], "reward": s["reward_info"]["reward"], **{k: round(v, 4) for k, v in cost.items()}})
    lat.sort()
    total = sum(r["agent"] + r["user"] for r in rows)
    return {
        "conversations": len(rows),
        "total_cost": round(total, 4),
        "cost_per_conversation": round(total / len(rows), 4),
        "agent_turn_latency_p50": round(statistics.median(lat), 2),
        "agent_turn_latency_p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2),
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=2))
