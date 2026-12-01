"""Label-free diagnostics: how much does B change what users see, and where?

These cost nothing but compute and are available before any judging. They do not say whether a
change is good or bad, but they tell you where to look, and how much of your traffic a swap
actually touches. (Whether churn predicts regressions is one of the questions in the study.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rbo(a: list[str], b: list[str], p: float = 0.9) -> float:
    """Rank-biased overlap (Webber et al., 2010), extrapolated, for two top-k lists of equal depth."""
    k = min(len(a), len(b))
    if k == 0:
        return float("nan")
    seen_a, seen_b, overlap, s = set(), set(), 0, 0.0
    for d in range(1, k + 1):
        x, y = a[d - 1], b[d - 1]
        if x == y:
            overlap += 1
        else:
            overlap += (x in seen_b) + (y in seen_a)
        seen_a.add(x)
        seen_b.add(y)
        s += overlap / d * p**d
    return float(overlap / k * p**k + (1 - p) / p * s)


def per_query(run_a: pd.DataFrame, run_b: pd.DataFrame, k: int) -> pd.DataFrame:
    la = run_a[run_a["rank"] < k].sort_values(["query_id", "rank"]).groupby("query_id").doc_id.agg(list)
    lb = run_b[run_b["rank"] < k].sort_values(["query_id", "rank"]).groupby("query_id").doc_id.agg(list)
    sa = run_a[run_a["rank"] == 0].set_index("query_id").score
    sb = run_b[run_b["rank"] == 0].set_index("query_id").score
    rows = []
    for qid in la.index.union(lb.index):
        a, b = la.get(qid, []), lb.get(qid, [])
        rows.append({
            "query_id": qid,
            "overlap": len(set(a) & set(b)) / max(k, 1),
            "rbo": rbo(a, b),
            "top1_same": bool(a and b and a[0] == b[0]),
            "new_in_b": len(set(b) - set(a)),
            "top_score_a": float(sa.get(qid, np.nan)),
            "top_score_b": float(sb.get(qid, np.nan)),
        })
    return pd.DataFrame(rows)


def summarize(diag: pd.DataFrame) -> dict:
    return {
        "queries": int(len(diag)),
        "mean_overlap": float(diag.overlap.mean()),
        "mean_rbo": float(diag.rbo.mean()),
        "top1_changed": float(1 - diag.top1_same.mean()),
        "heavily_changed": float((diag.overlap < 0.5).mean()),
        "unchanged": float((diag.overlap == 1.0).mean()),
    }
