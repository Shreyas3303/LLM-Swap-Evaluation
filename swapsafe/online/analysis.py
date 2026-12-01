"""Analyse online events: interleaving preference, shadow-mode churn and latency."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


def load(events: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    conn = sqlite3.connect(events)
    imp = pd.read_sql("SELECT * FROM impressions", conn)
    clk = pd.read_sql("SELECT * FROM clicks", conn)
    imp["results"] = imp["results"].map(json.loads)
    imp["shadow"] = imp["shadow"].map(lambda s: json.loads(s) if s else None)
    return imp, clk


def _sign_test(k: int, n: int) -> float:
    if n == 0:
        return float("nan")
    probs = [math.comb(n, i) * 0.5**n for i in range(n + 1)]
    return float(min(1.0, sum(p for p in probs if p <= probs[k] + 1e-12)))


def _boot(x: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    if len(x) == 0:
        return [float("nan"), float("nan")]
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def interleaving(imp: pd.DataFrame, clk: pd.DataFrame) -> dict:
    imp = imp[imp["mode"] == "interleave"]
    if imp.empty:
        return {}
    team = {(r.request_id, d): t for r in imp.itertuples() for d, t in r.results}
    c = clk[clk.request_id.isin(set(imp.request_id))].drop_duplicates(["request_id", "doc_id"])
    c = c.assign(team=[team.get((r, d)) for r, d in zip(c.request_id, c.doc_id)])
    per = c.groupby("request_id").team.agg(lambda t: (t == "B").sum() - (t == "A").sum())
    wa, wb, ties = int((per < 0).sum()), int((per > 0).sum()), int((per == 0).sum())
    outcome = np.where(per > 0, 1.0, np.where(per < 0, 0.0, 0.5))
    return {
        "impressions": int(len(imp)), "impressions_with_clicks": int(len(per)),
        "wins_A": wa, "wins_B": wb, "ties": ties,
        "preference_B": float(outcome.mean() - 0.5) if len(per) else float("nan"),
        "preference_B_ci95": [x - 0.5 for x in _boot(outcome)],
        "p_value": _sign_test(wb, wa + wb),
    }


def shadow(imp: pd.DataFrame) -> dict:
    s = imp[(imp["mode"] == "shadow") & imp.shadow.notna()]
    if s.empty:
        return {}
    ov = [len({d for d, _ in r} & set(sh)) / max(1, len(r)) for r, sh in zip(s.results, s.shadow)]
    top1 = [bool(r) and bool(sh) and r[0][0] != sh[0] for r, sh in zip(s.results, s.shadow)]
    return {
        "impressions": int(len(s)), "mean_overlap": float(np.mean(ov)), "top1_would_change": float(np.mean(top1)),
        "latency_ms": {sys_: {p: float(np.nanpercentile(s[f"latency_{sys_.lower()}_ms"], q)) for p, q in (("p50", 50), ("p95", 95))}
                       for sys_ in ("A", "B")},
    }


def summary(events: Path) -> dict:
    imp, clk = load(events)
    return {"interleaving": interleaving(imp, clk), "shadow": shadow(imp)}
