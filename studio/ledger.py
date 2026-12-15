"""Append model spend to runs/spend.jsonl (the same ledger the tau2 wrapper writes)."""
import json
import os
import threading
import time
from pathlib import Path

LEDGER = Path(__file__).resolve().parent.parent / "runs" / "spend.jsonl"
_LOCK = threading.Lock()


def record(model: str, cost: float, **extra) -> None:
    row = {"ts": time.time(), "run": os.environ.get("RUN_LABEL", "studio"), "model": model, "cost": round(cost, 6), **extra}
    with _LOCK, open(LEDGER, "a") as f:
        f.write(json.dumps(row) + "\n")


def total() -> float:
    return sum((json.loads(l).get("cost") or 0) for l in LEDGER.read_text().splitlines() if l.strip())
