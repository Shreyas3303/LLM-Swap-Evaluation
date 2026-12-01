"""Per-query ranking metrics from graded, pooled judgments.

Both systems are scored against the same pool (union of their top-k), so the ideal DCG is shared
and per-query differences are meaningful. A query only gets a value from a label source once that
source has graded every pooled result of that query.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

METRICS = ("ndcg@10", "p@10", "mrr@10", "success@10")
REL = 2  # grade >= REL counts as relevant for binary metrics


def _parse(metric: str) -> tuple[str, int]:
    name, _, k = metric.partition("@")
    return name, int(k or 10)


def score(ranked: list[str], grades: dict[str, int], metric: str) -> float:
    name, k = _parse(metric)
    top = ranked[:k]
    if name == "ndcg":
        dcg = sum((2 ** grades.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(top))
        ideal = sorted(grades.values(), reverse=True)[:k]
        idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
        return dcg / idcg if idcg > 0 else 0.0
    if name == "p":
        return sum(grades.get(d, 0) >= REL for d in top) / k
    if name == "mrr":
        return next((1 / (i + 1) for i, d in enumerate(top) if grades.get(d, 0) >= REL), 0.0)
    if name == "success":
        return float(any(grades.get(d, 0) >= REL for d in top))
    raise ValueError(f"unknown metric {metric}")


def ranked_lists(run: pd.DataFrame, k: int) -> dict[str, list[str]]:
    r = run[run["rank"] < k].sort_values(["query_id", "rank"])
    return r.groupby("query_id").doc_id.agg(list).to_dict()


def per_query_delta(
    run_a: pd.DataFrame, run_b: pd.DataFrame, labels: pd.DataFrame, k: int, metric: str
) -> pd.DataFrame:
    """DataFrame[query_id, a, b, delta] for queries whose whole pool is graded in `labels`."""
    la, lb = ranked_lists(run_a, k), ranked_lists(run_b, k)
    g = labels.groupby("query_id")
    grades = {q: dict(zip(df.doc_id, df.grade)) for q, df in g}
    rows = []
    for q in la.keys() | lb.keys():
        a, b = la.get(q, []), lb.get(q, [])
        gq = grades.get(q)
        if gq is None or any(d not in gq for d in set(a) | set(b)):
            continue
        sa, sb = score(a, gq, metric), score(b, gq, metric)
        rows.append((q, sa, sb, sb - sa))
    return pd.DataFrame(rows, columns=["query_id", "a", "b", "delta"])


def nan_mean(x) -> float:
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if len(x) else float("nan")
