"""Reject policy edits that contain anything specific to a benchmark task.

An edit must be a general rule a support lead would write. It may not contain a customer's name,
a user id, an order / reservation / item / flight number, an email, or any other identifier that appears
in a task's scenario or expected actions. The score must not be earned by leaking the answer key.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

DOMAINS = Path(__file__).resolve().parent.parent / "vendor/tau2-bench/data/tau2/domains"
ID_LIKE = re.compile(r"#?[A-Za-z_]*\d[\w#@.\-]*")  # anything with a digit: ids, order numbers, flights, zips
NAME_LIKE = re.compile(r"\b[A-Z][a-z]{2,}\b")
COMMON = {  # capitalised words that are ordinary policy vocabulary, not identifiers
    "You", "The", "If", "For", "Each", "When", "Before", "After", "Only", "Basic", "Economy", "Business",
    "Gold", "Silver", "Regular", "Yes", "No", "Note", "Users", "User", "Agent", "Order", "Orders",
}


@lru_cache(maxsize=None)
def task_identifiers(domain: str) -> frozenset[str]:
    tasks = json.loads((DOMAINS / domain / "tasks.json").read_text())
    blob_ids, names = set(), set()
    for t in tasks:
        sc = json.dumps((t.get("user_scenario") or {}).get("instructions") or {})
        acts = json.dumps(((t.get("evaluation_criteria") or {}).get("actions")) or [])
        for s in (sc, acts):
            blob_ids |= {m.strip(".,") for m in ID_LIKE.findall(s) if len(m.strip(".,")) >= 4}
        # names: "You are Mohamed Silva", "first_name": "Raj"
        names |= set(re.findall(r'"(?:first_name|last_name)": "([A-Z][a-z]+)"', acts))
        names |= set(re.findall(r"(?:You are|Your name is|name is) ([A-Z][a-z]+) ([A-Z][a-z]+)", sc) and
                     [n for pair in re.findall(r"(?:You are|Your name is|name is) ([A-Z][a-z]+) ([A-Z][a-z]+)", sc) for n in pair])
    return frozenset(blob_ids | (names - COMMON))


def check(added_text: str, domain: str) -> list[str]:
    """Return the task-specific tokens found in the added text (empty list = clean)."""
    ids = task_identifiers(domain)
    hits = {m.strip(".,") for m in ID_LIKE.findall(added_text)} & ids
    hits |= set(NAME_LIKE.findall(added_text)) & ids
    return sorted(hits)
