"""HTTP API for the studio. Phase 1 runs it locally against recorded runs; phase 2 hosts it with caps."""
from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from studio import edits, store
from studio.attribute import render_transcript
from studio.policy import split_policy

app = FastAPI(title="policy-studio")


def con():
    return store.connect()


@app.get("/api/workspaces")
def workspaces():
    c = con()
    out = []
    for w in c.execute("SELECT * FROM workspaces").fetchall():
        v = store.current_version(c, w["id"])
        out.append({**dict(w), "current_version": v["number"] if v else None})
    return out


@app.get("/api/workspaces/{ws}/versions")
def versions(ws: str):
    c = con()
    rows = c.execute("SELECT * FROM versions WHERE workspace=? ORDER BY number", (ws,)).fetchall()
    return [{k: (json.loads(r[k]) if k in ("diff", "check_result") and r[k] else r[k]) for k in r.keys() if k != "text"}
            for r in rows]


@app.get("/api/versions/{vid}")
def version(vid: int):
    c = con()
    v = store.version(c, vid)
    if not v:
        raise HTTPException(404)
    return {**{k: v[k] for k in v.keys()}, "lines": [l.to_dict() for l in split_policy(v["text"])],
            "diff": json.loads(v["diff"]) if v["diff"] else None,
            "check_result": json.loads(v["check_result"]) if v["check_result"] else None}


@app.get("/api/versions/{vid}/runs")
def runs(vid: int, split: str | None = None):
    c = con()
    out = []
    for r in store.runs_for(c, vid, split=split):
        a = store.attribution(c, r["id"])
        out.append({k: r[k] for k in ("id", "label", "domain", "split", "task_id", "trial", "reward", "category", "cost")}
                   | {"attribution": dict(a) if a else None})
    return out


@app.get("/api/runs/{rid}")
def conversation(rid: int):
    c = con()
    r = c.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
    if not r:
        raise HTTPException(404)
    sim = json.loads(r["sim"])
    a = store.attribution(c, rid)
    return {"id": rid, "task_id": r["task_id"], "split": r["split"], "reward": r["reward"], "category": r["category"],
            "messages": [{"i": i, "role": m["role"], "content": m.get("content"), "tool_calls": m.get("tool_calls")}
                         for i, m in enumerate(sim["messages"])],
            "attribution": dict(a) if a else None, "transcript_text": render_transcript(sim["messages"])}


class Proposal(BaseModel):
    text: str
    author: str
    reason: str
    motivating_run: int


@app.post("/api/workspaces/{ws}/versions")
def propose(ws: str, p: Proposal):
    try:
        vid = edits.propose(con(), ws, p.text, p.author, p.reason, p.motivating_run)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return version(vid)


@app.post("/api/versions/{vid}/check")
def check(vid: int):
    return edits.check(con(), vid)


class Ship(BaseModel):
    override_reason: str | None = None


@app.post("/api/versions/{vid}/ship")
def ship(vid: int, s: Ship):
    try:
        edits.ship(con(), vid, s.override_reason)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return version(vid)
