"""Choose which queries humans label, and collect those labels.

Validity rule: within each slice, labeled queries must be a uniform random sample of that slice's
queries. `sample_queries` guarantees it, both for the first round (proportional to slice size, at
least 2 per slice) and for follow-up rounds that target one suspicious slice.

Humans grade every pooled result of a labeled query (union of A's and B's top-k), shown in random
order without saying which system returned it, so labels can't favour either system.
"""

from __future__ import annotations

import random
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from swapsafe.workspace import Workspace


def sample_queries(ws: Workspace, n: int, slice_id: int | None = None, min_per_slice: int = 2, seed: int | None = None) -> pd.DataFrame:
    sl = ws.slices()
    taken = set(ws.label_tasks().query_id)
    avail = sl[~sl.query_id.isin(taken)]
    rng = np.random.default_rng(seed if seed is not None else ws.config.seed + len(taken))
    if slice_id is not None:
        avail = avail[avail.slice == slice_id]
        alloc = {slice_id: min(n, len(avail))}
    else:
        sizes = sl.groupby("slice").size()
        alloc = {}
        raw = sizes / sizes.sum() * n
        for s_, x in raw.items():
            alloc[s_] = max(min_per_slice, int(np.floor(x)))
        # hand out the remainder by largest fractional part
        rest = n - sum(alloc.values())
        for s_ in (raw - np.floor(raw)).sort_values(ascending=False).index[: max(rest, 0)]:
            alloc[s_] += 1
    picks = []
    for s_, m in alloc.items():
        cand = avail[avail.slice == s_].query_id.to_numpy()
        m = min(m, len(cand))
        if m:
            picks += [(q, int(s_)) for q in rng.choice(cand, m, replace=False)]
    batch = f"b{time.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:4]}"
    ws.db().executemany(
        "INSERT OR IGNORE INTO label_tasks (query_id, slice, batch, ts) VALUES (?,?,?,?)",
        [(q, s_, batch, time.time()) for q, s_ in picks],
    )
    return pd.DataFrame(picks, columns=["query_id", "slice"]).assign(batch=batch)


def pending(ws: Workspace, annotator_prefix: str = "human:") -> pd.DataFrame:
    """Label tasks whose pooled pairs are not all human-graded yet."""
    tasks = ws.label_tasks()
    if tasks.empty:
        return tasks
    pool = ws.pool()
    pool = pool[pool.query_id.isin(set(tasks.query_id))]
    h = ws.judgments(annotator_prefix)
    done = set(zip(h.query_id, h.doc_id))
    missing = pool[[(q, d) not in done for q, d in zip(pool.query_id, pool.doc_id)]]
    return tasks[tasks.query_id.isin(set(missing.query_id))]


def export_csv(ws: Workspace, path: Path, seed: int = 0) -> int:
    """Spreadsheet for offline labeling: fill in the `grade` column (0-3) and import it back."""
    todo = pending(ws)
    pool = ws.pool()
    pool = pool[pool.query_id.isin(set(todo.query_id))].sample(frac=1.0, random_state=seed)
    q = ws.queries().set_index("query_id").text
    c = ws.corpus().set_index("doc_id").text
    out = pool.assign(query=pool.query_id.map(q), result=pool.doc_id.map(c), grade="").sort_values("query_id", kind="stable")
    out.to_csv(path, index=False)
    return len(out)


def import_csv(ws: Workspace, path: Path, annotator: str) -> int:
    df = pd.read_csv(path, dtype={"query_id": str, "doc_id": str})
    df = df[pd.to_numeric(df.grade, errors="coerce").between(0, 3)]
    ws.add_judgments([(q, d, f"human:{annotator}", int(g), None) for q, d, g in zip(df.query_id, df.doc_id, df.grade)])
    return len(df)


def human_labels(ws: Workspace) -> pd.DataFrame:
    """One grade per pair; if several annotators graded a pair, use the rounded mean."""
    h = ws.judgments("human:")
    if h.empty:
        return h
    return h.groupby(["query_id", "doc_id"], as_index=False).grade.mean().assign(grade=lambda d: d.grade.round().astype(int))


# ----------------------------------------------------------------------------- web UI
class Labels(BaseModel):
    query_id: str
    grades: dict[str, int]


def make_app(ws: Workspace, annotator: str):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse

    app = FastAPI(title="swapsafe labeling")
    q = ws.queries().set_index("query_id")
    c = ws.corpus().set_index("doc_id")
    static = Path(__file__).parent / "static"

    @app.get("/")
    def page():
        return FileResponse(static / "label.html")

    @app.get("/api/next")
    def next_task():
        todo = pending(ws)
        total = len(ws.label_tasks())
        if todo.empty:
            return {"done": True, "total": total}
        qid = todo.query_id.iloc[0]
        pool = ws.pool()
        docs = pool[pool.query_id == qid].doc_id.tolist()
        random.Random(qid).shuffle(docs)  # blind + stable order
        return {
            "done": False, "remaining": int(len(todo)), "total": total, "query_id": qid,
            "query": q.text.get(qid, ""),
            "results": [{"doc_id": d, "text": str(c.text.get(d, ""))[:2000]} for d in docs],
        }

    @app.post("/api/label")
    def label(lab: Labels):
        if any(g not in (0, 1, 2, 3) for g in lab.grades.values()):
            raise HTTPException(422, "grades must be 0-3")
        ws.add_judgments([(lab.query_id, d, f"human:{annotator}", g, None) for d, g in lab.grades.items()])
        return {"ok": True}

    return app
