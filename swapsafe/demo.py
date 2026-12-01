"""A synthetic help-center search problem with a known answer, used by `swapsafe demo` and the tests.

Corpus: help articles about (topic, product, detail). A query asks about one (topic, product, detail).
True relevance: 3 = same topic+product+detail, 2 = same topic+product, 1 = same topic, 0 otherwise.

System A ignores product names (so it confuses products within a topic): worse almost everywhere.
System B reads product names, but confuses warranty vocabulary with returns vocabulary, so on
warranty questions it serves return-policy articles: better on average, worse on one slice. That is
exactly the situation an average-only comparison misses.

The simulated LLM judge is noisy and *lenient*: it often grades "same topic, wrong product" as
relevant. Judge-only estimates are therefore biased; human labels (here: the truth, with a little
noise) let PPI remove that bias.
"""

from __future__ import annotations

import itertools
import random
from pathlib import Path

import pandas as pd

from swapsafe.judge import TableJudge
from swapsafe.labeling import sample_queries
from swapsafe.retrieval import run_retrieval
from swapsafe.workspace import Config, ModelSpec, Workspace

TOPICS = {
    "shipping": "shipping delivery courier tracking parcel dispatch",
    "returns": "returns refund exchange label restocking",
    "warranty": "warranty guarantee repair defect coverage claim",
    "billing": "billing invoice charge payment card receipt",
    "account": "account login password profile signin email",
    "sizing": "sizing fit measurements chart length width",
    "care": "care washing cleaning storage maintenance stain",
    "discounts": "discounts coupon promo code sale voucher",
}
PRODUCTS = ["jacket", "sneakers", "backpack", "headphones", "blender", "lamp", "tent", "kettle", "drone", "camera"]
DETAILS = ["international", "express", "damaged", "missing", "late", "student", "gift", "bulk"]


def make_data(seed: int = 0, n_queries: int = 1600) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = random.Random(seed)
    docs, meta = [], {}
    for i, (t, p, d) in enumerate(itertools.product(TOPICS, PRODUCTS, DETAILS)):
        words = TOPICS[t].split()
        text = (f"{p} {t}: {d} " + " ".join(rng.sample(words, 3)) + f" for your {p}. "
                + " ".join(rng.sample(words, 2)) + f" {d} cases.")
        did = f"d{i:04d}"
        docs.append({"doc_id": did, "text": text})
        meta[did] = (t, p, d)
    queries, qrels = [], []
    for i in range(n_queries):
        t, p, d = rng.choice(list(TOPICS)), rng.choice(PRODUCTS), rng.choice(DETAILS)
        w = rng.choice(TOPICS[t].split())
        text = rng.choice([f"{w} {p} {d}", f"{d} {w} for my {p}", f"{p} {w} {d} help", f"how does {w} work for a {d} {p}"])
        qid = f"q{i:04d}"
        # `segment` = the help-center section the query came from, as a product team would log it
        queries.append({"query_id": qid, "text": text, "segment": t})
        for did, (tt, pp, dd) in meta.items():
            g = 3 if (tt, pp, dd) == (t, p, d) else 2 if (tt, pp) == (t, p) else 1 if tt == t else 0
            if g:
                qrels.append((qid, did, g))
    return pd.DataFrame(docs), pd.DataFrame(queries), pd.DataFrame(qrels, columns=["query_id", "doc_id", "grade"])


def noisy_labels(truth: pd.DataFrame, pool: pd.DataFrame, flip: float, lenient: float, seed: int) -> pd.DataFrame:
    """Labels for every pooled pair: truth, then lenient upgrades of grade-1 → 2, then random ±1 noise."""
    rng = random.Random(seed)
    t = {(q, d): g for q, d, g in truth.itertuples(index=False)}
    rows = []
    for q, d in zip(pool.query_id, pool.doc_id):
        g = t.get((q, d), 0)
        if g == 1 and rng.random() < lenient:
            g = 2
        if rng.random() < flip:
            g = min(3, max(0, g + rng.choice([-1, 1])))
        rows.append((q, d, g))
    return pd.DataFrame(rows, columns=["query_id", "doc_id", "grade"])


def build_demo(root: str | Path, seed: int = 0, n_queries: int = 1600, n_labels: int = 150) -> Workspace:
    corpus, queries, truth = make_data(seed, n_queries)
    names = " ".join(PRODUCTS)
    cfg = Config(
        model_a=ModelSpec(kind="hash", name="a;drop=" + names.replace(" ", ","), display="current-embedder"),
        model_b=ModelSpec(kind="hash", name="b;alias=" + ",".join(
            f"{w}:{r}" for w, r in zip(TOPICS["warranty"].split(), itertools.cycle(TOPICS["returns"].split()))),
            display="candidate-embedder"),
        k=10, judge="", n_slices=8, seed=seed,
    )
    ws = Workspace.create(root, corpus, queries, cfg)
    run_retrieval(ws)
    pool = ws.pool()
    judge = noisy_labels(truth, pool, flip=0.15, lenient=0.5, seed=seed + 1)
    TableJudge(judge, "llm:simulated-lenient-judge").apply(ws, pool)
    sample_queries(ws, n_labels, seed=seed)
    human = noisy_labels(truth, pool, flip=0.05, lenient=0.0, seed=seed + 2)
    tasks = set(ws.label_tasks().query_id)
    TableJudge(human[human.query_id.isin(tasks)], "human:simulated").apply(ws, pool[pool.query_id.isin(tasks)])
    truth.to_parquet(ws.root / "truth_qrels.parquet", index=False)
    return ws
