"""The real study: on public retrieval benchmarks, how often would a team pick the wrong embedding
model, and how often does an "upgrade" hide a regression on some slice of queries?

For each dataset and each pair of models (A, B):
  1. Truth: per-query NDCG@10 difference from the dataset's human relevance labels (qrels), on all
     test queries. Unjudged results count as irrelevant (standard practice; see caveats in README).
  2. Leaderboard: does the model with the higher public leaderboard score actually win here?
  3. Hidden regressions: B wins overall (significantly), yet some query slice is significantly worse
     (paired test per slice, Benjamini-Hochberg across slices), using the truth labels.
  4. (with --judge) swapsafe's estimate: LLM judge on every pooled result + n human labels
     (simulated by sampling n queries' qrels), repeated `reps` times: coverage, width, decisions
     vs judge-only and human-only.

    python benchmarks/beir_study.py --config benchmarks/study.json --out results/beir
Findings 1-3 need only embeddings (GPU helps). Finding 4 needs an LLM judge: a paid API, or a free
open model served locally (Ollama/vLLM) through OPENAI_BASE_URL, e.g. on the Colab GPU (see the notebook).
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from swapsafe.judge import LLMJudge, TableJudge, judge_pool
from swapsafe.loaders import load_beir
from swapsafe.metrics import per_query_delta
from swapsafe.ppi import benjamini_hochberg, classical, ppi_mean, stratified
from swapsafe.retrieval import run_retrieval
from swapsafe.workspace import Config, ModelSpec, Workspace

log = logging.getLogger("study")


def pair_workspace(root: Path, ds: str, corpus, queries, ma: dict, mb: dict, k: int) -> Workspace:
    name = f"{ma['id']}__{mb['id']}"
    path = root / ds / name
    if (path / "config.json").exists():
        return Workspace(path)
    shared = root / ds / "_cache"
    shared.mkdir(parents=True, exist_ok=True)
    spec = lambda m: ModelSpec(kind=m["kind"], name=m["name"], query_prefix=m.get("query_prefix", ""),  # noqa: E731
                               doc_prefix=m.get("doc_prefix", ""), display=m["id"])
    ws = Workspace.create(path, corpus, queries, Config(model_a=spec(ma), model_b=spec(mb), k=k))
    (ws.root / "cache").symlink_to(shared.resolve(), target_is_directory=True)  # embeddings shared across pairs
    return ws


def truth_analysis(ws: Workspace, qrels: pd.DataFrame, k: int, fdr: float = 0.1) -> dict:
    pool = ws.pool()
    tl = pool.merge(qrels, how="left", on=["query_id", "doc_id"]).fillna({"grade": 0}).astype({"grade": int})
    d = per_query_delta(ws.run("A"), ws.run("B"), tl, k, f"ndcg@{k}").merge(ws.slices(), on="query_id")
    overall = classical(d.delta.to_numpy())
    rows = []
    for s, part in d.groupby("slice"):
        p = stats.ttest_1samp(part.delta, 0).pvalue if len(part) > 2 and part.delta.std() > 0 else np.nan
        rows.append((s, len(part), part.delta.mean(), p))
    sl = pd.DataFrame(rows, columns=["slice", "n", "delta", "p"])
    sl["q"] = benjamini_hochberg(sl.p.to_numpy())
    winner = "B" if overall.lo > 0 else "A" if overall.hi < 0 else "tie"
    loser_side = sl[(sl.q < fdr) & ((sl.delta < 0) if winner == "B" else (sl.delta > 0))] if winner != "tie" else sl.iloc[:0]
    return {
        "delta": overall.est, "lo": overall.lo, "hi": overall.hi, "winner": winner,
        "hidden_regression": bool(len(loser_side)),
        "hidden_regression_share": float(loser_side.n.sum() / max(1, sl.n.sum())),
        "worst_slice_delta": float(sl.delta.min() if winner == "B" else -sl.delta.max()) if len(sl) else np.nan,
        "_d": d, "_tl": tl,
    }


def ppi_reps(ws: Workspace, truth: dict, judge_source: str, k: int, ns: list[int], reps: int, seed: int = 0) -> list[dict]:
    dj = per_query_delta(ws.run("A"), ws.run("B"), ws.judgments(judge_source), k, f"ndcg@{k}").set_index("query_id")
    d = truth["_d"].set_index("query_id")
    common = d.index.intersection(dj.index)
    D, Dj, S = d.loc[common, "delta"].to_numpy(), dj.loc[common, "delta"].to_numpy(), d.loc[common, "slice"].to_numpy()
    true = float(D.mean())
    out = [{"method": "judge-only", "n": 0, **_score(classical(Dj, method="judge-only"), true)}]
    rng = np.random.default_rng(seed)
    ids, sizes = np.unique(S, return_counts=True)
    w = dict(zip(ids, sizes))
    for n in ns:
        for _ in range(reps):
            lab = np.zeros(len(D), bool)
            for s, m in zip(ids, np.maximum(2, np.round(sizes / sizes.sum() * n)).astype(int)):
                mem = np.flatnonzero(S == s)
                lab[rng.choice(mem, min(m, len(mem)), replace=False)] = True
            per_p = {s: ppi_mean(D[(S == s) & lab], Dj[(S == s) & lab], Dj[(S == s) & ~lab]) for s in ids}
            per_h = {s: classical(D[(S == s) & lab]) for s in ids}
            out.append({"method": "ppi", "n": n, **_score(stratified(per_p, w), true)})
            out.append({"method": "human-only", "n": n, **_score(stratified(per_h, w, method="human-only"), true)})
    return out


def _score(e, true) -> dict:
    return {"est": e.est, "width": e.hi - e.lo, "covered": bool(e.lo <= true <= e.hi),
            "correct_call": bool((e.lo > 0 and true > 0) or (e.hi < 0 and true < 0)),
            "wrong_call": bool((e.lo > 0 and true < 0) or (e.hi < 0 and true > 0))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/beir"))
    ap.add_argument("--judge", help="override config judge, e.g. openai:gpt-4.1-mini; omit for findings 1-2 only")
    ap.add_argument("--judge-brief", action="store_true", help="grade-only judge prompt (fast on small local models)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = json.loads(a.config.read_text())
    judge_spec = a.judge or cfg.get("judge")
    k = cfg.get("k", 10)
    a.out.mkdir(parents=True, exist_ok=True)
    pairs_rows, est_rows = [], []
    for ds in cfg["datasets"]:
        corpus, queries, qrels = load_beir(ds["path"], ds.get("split", "test"))
        if cfg.get("max_queries") and len(queries) > cfg["max_queries"]:
            queries = queries.sample(cfg["max_queries"], random_state=0)
        models = cfg["models"]
        pairs = list(itertools.combinations(models, 2))
        log.info("%s: %d docs, %d queries, %d model pairs", ds["name"], len(corpus), len(queries), len(pairs))
        for ma, mb in pairs:
            ws = pair_workspace(a.out / "workspaces", ds["name"], corpus, queries, ma, mb, k)
            if not (ws.root / "runs" / "B.parquet").exists():
                run_retrieval(ws)
            t = truth_analysis(ws, qrels, k)
            lb_a, lb_b = ma.get("leaderboard"), mb.get("leaderboard")
            lb_pick = None if lb_a is None or lb_b is None else ("B" if lb_b > lb_a else "A")
            row = {"dataset": ds["name"], "A": ma["id"], "B": mb["id"], **{x: v for x, v in t.items() if not x.startswith("_")},
                   "leaderboard_pick": lb_pick,
                   "leaderboard_wrong": None if lb_pick is None or t["winner"] == "tie" else lb_pick != t["winner"]}
            pairs_rows.append(row)
            if judge_spec:
                judge = LLMJudge(judge_spec, brief=a.judge_brief or cfg.get("judge_brief", False))
                _share_judgments(ws, a.out / "workspaces" / ds["name"] / "_judge.parquet", judge.source, pull=True)
                judge_pool(ws, judge, workers=cfg.get("judge_workers", 8))
                _share_judgments(ws, a.out / "workspaces" / ds["name"] / "_judge.parquet", judge.source, pull=False)
                TableJudge(qrels, "qrels").apply(ws)
                for r in ppi_reps(ws, t, judge.source, k, cfg.get("labels", [50, 100, 200]), cfg.get("reps", 200)):
                    est_rows.append({"dataset": ds["name"], "A": ma["id"], "B": mb["id"], **r})
    pairs_df = pd.DataFrame(pairs_rows)
    pairs_df.to_csv(a.out / "pairs.csv", index=False)
    decided = pairs_df[pairs_df.winner != "tie"]
    summary = {
        "pairs": int(len(pairs_df)),
        "pairs_with_significant_winner": int(len(decided)),
        "leaderboard_wrong_rate": float(decided.leaderboard_wrong.dropna().mean()) if decided.leaderboard_wrong.notna().any() else None,
        "hidden_regression_rate": float(decided.hidden_regression.mean()) if len(decided) else None,
        "mean_share_of_queries_regressed_when_hidden": float(decided[decided.hidden_regression].hidden_regression_share.mean())
        if decided.hidden_regression.any() else None,
    }
    if est_rows:
        est = pd.DataFrame(est_rows)
        est.to_csv(a.out / "estimators.csv", index=False)
        summary["estimators"] = est.groupby(["method", "n"])[["covered", "width", "correct_call", "wrong_call"]].mean().reset_index().to_dict("records")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


def _share_judgments(ws: Workspace, shared: Path, source: str, pull: bool) -> None:
    """Pools overlap heavily across model pairs on the same dataset: never pay to judge a pair twice."""
    if pull:
        if shared.exists():
            s = pd.read_parquet(shared)
            pool = ws.pool()
            s = s.merge(pool, on=["query_id", "doc_id"])
            ws.add_judgments([(q, d, source, int(g), None) for q, d, g in zip(s.query_id, s.doc_id, s.grade)])
        return
    mine = ws.judgments(source)[["query_id", "doc_id", "grade"]]
    if shared.exists():
        mine = pd.concat([pd.read_parquet(shared), mine]).drop_duplicates(["query_id", "doc_id"])
    tmp = shared.with_suffix(f".{os.getpid()}.tmp")
    mine.to_parquet(tmp, index=False)
    tmp.replace(shared)


if __name__ == "__main__":
    main()
