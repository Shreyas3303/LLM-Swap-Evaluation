"""Embed corpus + queries with each system's model, retrieve top-k, and cluster queries into slices."""

from __future__ import annotations

import logging

import faiss
import numpy as np
import pandas as pd

from swapsafe.embedders import cached_embed, l2norm, load_embedder
from swapsafe.workspace import ModelSpec, Workspace

log = logging.getLogger(__name__)


def embed_system(ws: Workspace, spec: ModelSpec) -> tuple[np.ndarray, np.ndarray]:
    corpus, queries = ws.corpus(), ws.queries()
    emb = load_embedder(spec)
    if spec.doc_field == "image":
        if "image_path" not in corpus:
            raise ValueError("doc_field=image needs an image_path column in the corpus")
        D = cached_embed(spec, emb, [str(ws.root / p) if not str(p).startswith("/") else str(p) for p in corpus.image_path],
                         False, "image", ws.cache_dir)
    else:
        D = cached_embed(spec, emb, corpus.text.fillna("").tolist(), False, "text", ws.cache_dir)
    has_img = "image_path" in queries and queries.image_path.fillna("").str.len().gt(0).any()
    Q = cached_embed(spec, emb, queries.text.fillna("").tolist(), True, "text", ws.cache_dir)
    if has_img:  # photo queries (optionally with text): average text and image embeddings
        mask = queries.image_path.fillna("").str.len().gt(0).to_numpy()
        paths = [str(ws.root / p) for p in queries.image_path[mask]]
        QI = cached_embed(spec, emb, paths, True, "image", ws.cache_dir)
        has_text = queries.text.fillna("").str.len().gt(0).to_numpy()[mask]
        Q = Q.copy()
        Q[mask] = l2norm(np.where(has_text[:, None], 0.5 * Q[mask] + 0.5 * QI, QI))
    return Q, D


def search(Q: np.ndarray, D: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    index = faiss.IndexFlatIP(D.shape[1])
    index.add(np.ascontiguousarray(D, np.float32))
    return index.search(np.ascontiguousarray(Q, np.float32), k)


def to_run(query_ids, doc_ids, scores, rows) -> pd.DataFrame:
    k = rows.shape[1]
    qi = np.repeat(np.arange(len(query_ids)), k)
    flat = rows.ravel()
    ok = flat >= 0
    return pd.DataFrame({
        "query_id": np.asarray(query_ids)[qi[ok]],
        "doc_id": np.asarray(doc_ids)[flat[ok]],
        "rank": np.tile(np.arange(k), len(query_ids))[ok],
        "score": scores.ravel()[ok],
    })


def cluster_queries(Q: np.ndarray, n_slices: int = 0, seed: int = 0) -> np.ndarray:
    """k-means over query embeddings. Auto k ~ N/150, between 4 and 16."""
    n = len(Q)
    k = n_slices or int(np.clip(round(n / 150), 4, 16))
    k = max(1, min(k, n // 10)) if n >= 20 else 1
    if k == 1:
        return np.zeros(n, dtype=int)
    km = faiss.Kmeans(Q.shape[1], k, niter=25, seed=seed, spherical=True, verbose=False)
    km.train(np.ascontiguousarray(Q, np.float32))
    _, a = km.index.search(np.ascontiguousarray(Q, np.float32), 1)
    return a.ravel().astype(int)


def run_retrieval(ws: Workspace, depth: int = 100) -> None:
    cfg = ws.config
    corpus, queries = ws.corpus(), ws.queries()
    depth = max(depth, cfg.k)
    qa = None
    for system, spec in (("A", cfg.model_a), ("B", cfg.model_b)):
        log.info("embedding + retrieving with %s (%s)", system, spec.label)
        Q, D = embed_system(ws, spec)
        scores, rows = search(Q, D, min(depth, len(corpus)))
        ws.save_run(system, to_run(queries.query_id, corpus.doc_id, scores, rows))
        if system == "A":
            qa = Q
    write_slices(ws, queries, qa)


def write_slices(ws: Workspace, queries: pd.DataFrame, qa: np.ndarray) -> None:
    """Slices come from a `segment` column if the queries have one (product area, locale, customer
    tier: whatever your team already reports on); otherwise from k-means in system A's query space."""
    if "segment" in queries and queries.segment.notna().all():
        names = sorted(queries.segment.astype(str).unique())
        idx = {n: i for i, n in enumerate(names)}
        df = pd.DataFrame({"query_id": queries.query_id, "slice": queries.segment.astype(str).map(idx),
                           "name": queries.segment.astype(str)})
    else:
        df = pd.DataFrame({"query_id": queries.query_id, "slice": cluster_queries(qa, ws.config.n_slices, ws.config.seed)})
    df.to_parquet(ws.root / "slices.parquet", index=False)
