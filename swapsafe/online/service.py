"""Step 2 of a swap: validate B on live traffic before cutting over.

A small search service over the workspace corpus that serves both systems:

    shadow      serve A; compute B on the same query in the background and log both lists
                (zero user risk; measures B's latency and how often users *would* see different results)
    interleave  team-draft interleaving of A and B on every query (Radlinski et al., 2008); a click
                credits the system that contributed the clicked result. Detects a preference with far
                fewer users than a 50/50 A/B test.
    a | b       serve only one system (cutover / rollback)

    swapsafe serve WS --mode interleave --port 8000

In a real deployment you would put this logic inside your existing search service; this module is
the reference implementation and what the tests and demo use.
"""

from __future__ import annotations

import json
import random
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import faiss
import numpy as np
from pydantic import BaseModel

from swapsafe.embedders import load_embedder
from swapsafe.retrieval import embed_system
from swapsafe.workspace import Workspace

SCHEMA = """
CREATE TABLE IF NOT EXISTS impressions (
    request_id TEXT PRIMARY KEY, ts REAL, session_id TEXT, mode TEXT, query TEXT,
    results TEXT,     -- JSON [[doc_id, team], ...] as displayed; team A/B (interleave) or served system
    shadow TEXT,      -- JSON [doc_id, ...] from the non-served system (shadow mode)
    latency_a_ms REAL, latency_b_ms REAL
);
CREATE TABLE IF NOT EXISTS clicks (request_id TEXT, ts REAL, doc_id TEXT, position INTEGER);
"""


def team_draft(a: list[str], b: list[str], k: int, rng: random.Random) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    ia = ib = na = nb = 0
    while len(out) < k:
        while ia < len(a) and a[ia] in seen:
            ia += 1
        while ib < len(b) and b[ib] in seen:
            ib += 1
        if ia >= len(a) and ib >= len(b):
            break
        a_turn = na < nb or (na == nb and rng.random() < 0.5)
        if (a_turn and ia < len(a)) or ib >= len(b):
            out.append((a[ia], "A"))
            seen.add(a[ia])
            na += 1
        else:
            out.append((b[ib], "B"))
            seen.add(b[ib])
            nb += 1
    return out


class System:
    def __init__(self, ws: Workspace, which: str):
        spec = ws.config.model_a if which == "A" else ws.config.model_b
        self.spec = spec
        self.embedder = load_embedder(spec)
        _, D = embed_system(ws, spec)  # cached corpus embeddings
        self.index = faiss.IndexFlatIP(D.shape[1])
        self.index.add(np.ascontiguousarray(D, np.float32))
        self.doc_ids = ws.corpus().doc_id.to_numpy()

    def search(self, query: str, k: int) -> tuple[list[str], float]:
        t0 = time.perf_counter()
        q = self.embedder.embed_texts([query], is_query=True)
        _, rows = self.index.search(q, k)
        return [self.doc_ids[r] for r in rows[0] if r >= 0], (time.perf_counter() - t0) * 1e3


class Service:
    def __init__(self, ws: Workspace, mode: str = "shadow", events: Path | None = None):
        if mode not in ("shadow", "interleave", "a", "b"):
            raise ValueError("mode must be shadow, interleave, a or b")
        self.ws, self.mode, self.k = ws, mode, ws.config.k
        self.A, self.B = System(ws, "A"), System(ws, "B")
        self.text = ws.corpus().set_index("doc_id").text
        self.db = sqlite3.connect(events or ws.root / "events.sqlite", check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def search(self, query: str, session_id: str | None = None) -> dict:
        rid = uuid.uuid4().hex
        a, la = self.A.search(query, self.k) if self.mode != "b" else ([], None)
        b, lb = self.B.search(query, self.k) if self.mode != "a" else ([], None)
        shadow = None
        if self.mode == "interleave":
            shown = team_draft(a, b, self.k, random.Random(rid))
        elif self.mode == "b":
            shown = [(d, "B") for d in b]
        else:
            shown = [(d, "A") for d in a]
            shadow = b if self.mode == "shadow" else None
        with self.lock:
            self.db.execute(
                "INSERT INTO impressions VALUES (?,?,?,?,?,?,?,?,?)",
                (rid, time.time(), session_id, self.mode, query, json.dumps(shown),
                 json.dumps(shadow) if shadow is not None else None, la, lb),
            )
        return {"request_id": rid, "mode": self.mode,
                "results": [{"doc_id": d, "position": i, "text": str(self.text.get(d, ""))[:300]} for i, (d, _) in enumerate(shown)]}

    def click(self, request_id: str, doc_id: str, position: int | None) -> None:
        with self.lock:
            self.db.execute("INSERT INTO clicks VALUES (?,?,?,?)", (request_id, time.time(), doc_id, position))


class Query(BaseModel):
    query: str
    session_id: str | None = None


class Click(BaseModel):
    request_id: str
    doc_id: str
    position: int | None = None


def make_app(ws: Workspace, mode: str, events: Path | None = None):
    from fastapi import FastAPI

    svc = Service(ws, mode, events)
    app = FastAPI(title="swapsafe online validation")
    app.state.svc = svc

    @app.post("/search")
    def search(q: Query):
        return svc.search(q.query, q.session_id)

    @app.post("/click")
    def click(c: Click):
        svc.click(c.request_id, c.doc_id, c.position)
        return {"ok": True}

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": svc.mode, "a": svc.A.spec.label, "b": svc.B.spec.label}

    return app
