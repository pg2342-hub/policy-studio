"""SQLite store: workspaces, policy versions, conversations (runs) and attributions."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "runs" / "studio.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS workspaces (
  id TEXT PRIMARY KEY, name TEXT, domain TEXT, kind TEXT,          -- kind: scored | shown
  source_url TEXT, source_note TEXT, created_at REAL
);
CREATE TABLE IF NOT EXISTS versions (
  id INTEGER PRIMARY KEY, workspace TEXT, number INTEGER, parent_id INTEGER,
  text TEXT, author TEXT, reason TEXT, motivating_run INTEGER,
  status TEXT,                                                      -- draft | shipped | rejected
  diff TEXT, check_result TEXT, gate TEXT, created_at REAL,
  UNIQUE(workspace, number)
);
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY, version_id INTEGER, label TEXT, domain TEXT, split TEXT,
  task_id TEXT, trial INTEGER, reward REAL, category TEXT, cost REAL,
  sim TEXT, task TEXT, created_at REAL,
  UNIQUE(version_id, label, task_id, trial)
);
CREATE TABLE IF NOT EXISTS attributions (
  run_id INTEGER PRIMARY KEY, verdict TEXT, turn INTEGER, line_id TEXT, quote TEXT,
  explanation TEXT, checks TEXT, proposal TEXT, cost REAL, model TEXT, created_at REAL
);
"""


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def add_workspace(con, id: str, name: str, domain: str, kind: str, source_url: str = "", source_note: str = "") -> None:
    con.execute("INSERT OR IGNORE INTO workspaces VALUES (?,?,?,?,?,?,?)",
                (id, name, domain, kind, source_url, source_note, time.time()))
    con.commit()


def add_version(con, workspace: str, text: str, author: str, reason: str, parent_id: int | None = None,
                motivating_run: int | None = None, status: str = "draft", diff: dict | None = None) -> int:
    n = con.execute("SELECT COALESCE(MAX(number),0)+1 FROM versions WHERE workspace=?", (workspace,)).fetchone()[0]
    cur = con.execute(
        "INSERT INTO versions (workspace, number, parent_id, text, author, reason, motivating_run, status, diff, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)",
        (workspace, n, parent_id, text, author, reason, motivating_run, status, json.dumps(diff) if diff else None, time.time()))
    con.commit()
    return cur.lastrowid


def current_version(con, workspace: str):
    return con.execute("SELECT * FROM versions WHERE workspace=? AND status='shipped' ORDER BY number DESC LIMIT 1",
                       (workspace,)).fetchone()


def version(con, version_id: int):
    return con.execute("SELECT * FROM versions WHERE id=?", (version_id,)).fetchone()


def update_version(con, version_id: int, **fields) -> None:
    sets = ", ".join(f"{k}=?" for k in fields)
    vals = [json.dumps(v) if isinstance(v, (dict, list)) else v for v in fields.values()]
    con.execute(f"UPDATE versions SET {sets} WHERE id=?", (*vals, version_id))
    con.commit()


def add_run(con, version_id: int, label: str, domain: str, split: str, sim: dict, task: dict, category: str, cost: float) -> int:
    cur = con.execute(
        "INSERT OR REPLACE INTO runs (version_id, label, domain, split, task_id, trial, reward, category, cost, sim, task, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (version_id, label, domain, split, str(sim["task_id"]), sim.get("trial", 0),
         (sim.get("reward_info") or {}).get("reward"), category, cost, json.dumps(sim), json.dumps(task), time.time()))
    con.commit()
    return cur.lastrowid


def add_attribution(con, run_id: int, a) -> None:
    con.execute("INSERT OR REPLACE INTO attributions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, a.verdict, a.turn, a.line_id, a.quote, a.explanation, json.dumps(a.checks),
                 json.dumps(a.proposal), a.cost, a.model, time.time()))
    con.commit()


def runs_for(con, version_id: int, split: str | None = None, task_ids: list[str] | None = None):
    q, args = "SELECT * FROM runs WHERE version_id=?", [version_id]
    if split:
        q += " AND split=?"; args.append(split)
    rows = con.execute(q, args).fetchall()
    return [r for r in rows if task_ids is None or r["task_id"] in task_ids]


def attribution(con, run_id: int):
    return con.execute("SELECT * FROM attributions WHERE run_id=?", (run_id,)).fetchone()
