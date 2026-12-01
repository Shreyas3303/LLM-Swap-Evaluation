"""Turn a workspace (runs + judge grades + human grades) into the verdict, slice table and examples."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from swapsafe import diagnostics
from swapsafe.labeling import human_labels
from swapsafe.metrics import per_query_delta, ranked_lists
from swapsafe.ppi import Estimate, benjamini_hochberg, classical, labels_needed, ppi_mean, stratified
from swapsafe.workspace import Workspace

_STOP = set(
    "a an and are as at be by can do does for from has have how i in is it its of on or that the this to "
    "was what when where which who why will with you your my me we our not no vs".split()
)


def slice_names(queries: pd.DataFrame, slices: pd.DataFrame, top: int = 4) -> dict[int, str]:
    """Given segment names if present; else class-based TF-IDF (words frequent in a slice, rare elsewhere)."""
    if "name" in slices:
        return {int(s): str(n) for s, n in slices.drop_duplicates("slice")[["slice", "name"]].itertuples(index=False)}
    df = queries.merge(slices, on="query_id")
    counts = {}
    for s, part in df.groupby("slice"):
        c = Counter(w for t in part.text.fillna("") for w in re.findall(r"[a-z][a-z0-9\-]+", t.lower()) if w not in _STOP and len(w) > 2)
        counts[s] = c
    n_slices = len(counts)
    doc_freq = Counter(w for c in counts.values() for w in c)
    names = {}
    for s, c in counts.items():
        tot = sum(c.values()) or 1
        scored = sorted(c, key=lambda w: -(c[w] / tot) * math.log(1 + n_slices / doc_freq[w]))
        names[int(s)] = ", ".join(scored[:top]) if scored else f"slice {s}"
    return names


def judge_agreement(judge: pd.DataFrame, human: pd.DataFrame) -> dict:
    m = judge.merge(human, on=["query_id", "doc_id"], suffixes=("_j", "_h"))
    if m.empty:
        return {"pairs": 0}
    gj, gh = m.grade_j.to_numpy(float), m.grade_h.to_numpy(float)
    # quadratic-weighted kappa over grades 0..3
    k = 4
    obs = np.zeros((k, k))
    for a, b in zip(gj.astype(int), gh.astype(int)):
        obs[a, b] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    qwk = 1 - (W * obs).sum() / (W * E).sum() if (W * E).sum() > 0 else float("nan")
    return {
        "pairs": int(len(m)),
        "exact": float((gj == gh).mean()),
        "within_1": float((abs(gj - gh) <= 1).mean()),
        "judge_mean_minus_human_mean": float(gj.mean() - gh.mean()),
        "qwk": float(qwk),
    }


def _latest_llm_source(ws: Workspace) -> str | None:
    j = ws.judgments("llm:")
    if j.empty:
        return None
    return j.groupby("source").ts.max().idxmax()


def analyze(
    ws: Workspace,
    judge_source: str | None = None,
    metric: str | None = None,
    alpha: float = 0.05,
    fdr: float = 0.10,
    min_effect: float = 0.02,
) -> dict:
    cfg = ws.config
    metric = metric or cfg.metric
    k = cfg.k
    run_a, run_b = ws.run("A"), ws.run("B")
    queries, sl = ws.queries(), ws.slices()
    judge_source = judge_source or _latest_llm_source(ws)

    diag = diagnostics.per_query(run_a, run_b, k).merge(sl[["query_id", "slice"]], on="query_id")
    hl = human_labels(ws)
    jl = ws.judgments(judge_source) if judge_source else pd.DataFrame(columns=["query_id", "doc_id", "grade"])

    dj = per_query_delta(run_a, run_b, jl, k, metric) if len(jl) else pd.DataFrame(columns=["query_id", "a", "b", "delta"])
    dh = per_query_delta(run_a, run_b, hl, k, metric) if len(hl) else pd.DataFrame(columns=["query_id", "a", "b", "delta"])
    tasks = ws.label_tasks()
    # only humans' labels on *sampled* queries are a random sample; ad-hoc labels are ignored for inference
    dh = dh[dh.query_id.isin(set(tasks.query_id))]

    universe = sl[sl.query_id.isin(set(dj.query_id))] if len(dj) else sl
    sizes = universe.groupby("slice").size().to_dict()
    names = slice_names(queries, sl)

    per_slice_ppi: dict[int, Estimate] = {}
    per_slice_h: dict[int, Estimate] = {}
    per_slice_ppi_a: dict[int, Estimate] = {}
    per_slice_ppi_b: dict[int, Estimate] = {}
    rows = []
    resid = []
    for s in sorted(sizes):
        qs = set(universe[universe.slice == s].query_id)
        j_s = dj[dj.query_id.isin(qs)].set_index("query_id")
        h_s = dh[dh.query_id.isin(qs)].set_index("query_id")
        lab = h_s.index.intersection(j_s.index)
        unl = j_s.index.difference(h_s.index)
        if len(j_s):
            e = ppi_mean(h_s.loc[lab, "delta"], j_s.loc[lab, "delta"], j_s.loc[unl, "delta"], alpha)
            ea = ppi_mean(h_s.loc[lab, "a"], j_s.loc[lab, "a"], j_s.loc[unl, "a"], alpha)
            eb = ppi_mean(h_s.loc[lab, "b"], j_s.loc[lab, "b"], j_s.loc[unl, "b"], alpha)
            if len(lab) > 1 and e.lam is not None:
                resid += list(h_s.loc[lab, "delta"] - e.lam * j_s.loc[lab, "delta"])
        else:  # no judge: human-only
            e = classical(h_s.delta, alpha, n_total=len(qs))
            ea, eb = classical(h_s.a, alpha), classical(h_s.b, alpha)
        e.n_total = len(qs)
        per_slice_ppi[s], per_slice_ppi_a[s], per_slice_ppi_b[s] = e, ea, eb
        per_slice_h[s] = classical(h_s.delta, alpha, n_total=len(qs))
        jo = classical(j_s.delta, alpha, method="judge-only") if len(j_s) else None
        d_s = diag[diag.slice == s]
        rows.append({
            "slice": int(s), "name": names.get(int(s), str(s)), "queries": len(qs),
            "share": len(qs) / max(1, sum(sizes.values())),
            "overlap": float(d_s.overlap.mean()) if len(d_s) else float("nan"),
            "top1_changed": float(1 - d_s.top1_same.mean()) if len(d_s) else float("nan"),
            "labeled": int(len(lab)),
            "est": e.est, "lo": e.lo, "hi": e.hi, "p": e.p_value,
            "judge_est": jo.est if jo else float("nan"), "judge_lo": jo.lo if jo else float("nan"),
            "judge_hi": jo.hi if jo else float("nan"),
        })
    table = pd.DataFrame(rows)
    if len(table):
        table["q"] = benjamini_hochberg(table.p.to_numpy())
        resid_sd = float(np.std(resid, ddof=1)) if len(resid) > 2 else float(dh.delta.std()) if len(dh) > 2 else float("nan")

        def need(r) -> int:
            return labels_needed(resid_sd, max(abs(r.judge_est), min_effect), alpha) if np.isfinite(r.judge_est) else -1

        def status(r):
            if r.labeled >= 2 and np.isfinite(r.q) and r.q < fdr:
                return "regression" if r.est < 0 else "improvement"
            judge_sig = (np.isfinite(r.judge_hi) and r.judge_hi < 0) or (np.isfinite(r.judge_lo) and r.judge_lo > 0)
            if judge_sig:
                direction = "regression" if r.judge_est < 0 else "improvement"
                if r.labeled < need(r):
                    return f"suspected {direction}"
                return f"judge-only {direction} (humans disagree)"
            return "no clear change"

        table["status"] = table.apply(status, axis=1)
        table["labels_to_confirm"] = [
            max(0, need(r) - r.labeled) if r.status.startswith("suspected") else 0 for r in table.itertuples()
        ]
    else:
        resid_sd = float("nan")

    overall = stratified(per_slice_ppi, sizes, alpha, "ppi")
    overall_a = stratified(per_slice_ppi_a, sizes, alpha, "ppi")
    overall_b = stratified(per_slice_ppi_b, sizes, alpha, "ppi")
    human_only = stratified(per_slice_h, sizes, alpha, "human-only")
    judge_only = classical(dj.delta, alpha, method="judge-only") if len(dj) else None

    agreement = judge_agreement(jl, hl) if len(jl) and len(hl) else {"pairs": 0}
    if len(dh) and len(dj):
        m = dh.merge(dj, on="query_id", suffixes=("_h", "_j"))
        agreement["delta_corr"] = float(np.corrcoef(m.delta_h, m.delta_j)[0, 1]) if len(m) > 2 and m.delta_j.std() > 0 else float("nan")

    verdict = _verdict(overall, judge_only, table)
    return {
        "metric": metric, "k": k, "alpha": alpha, "fdr": fdr,
        "model_a": cfg.model_a.label, "model_b": cfg.model_b.label, "judge": judge_source,
        "queries": int(len(queries)), "judged_queries": int(len(dj)), "human_labeled_queries": int(len(dh)),
        "overall": {"ppi": overall.to_dict(), "human_only": human_only.to_dict(),
                    "judge_only": judge_only.to_dict() if judge_only else None,
                    "a": overall_a.to_dict(), "b": overall_b.to_dict()},
        "power": {"resid_sd": resid_sd, "min_effect": min_effect,
                  "labels_needed": labels_needed(resid_sd, min_effect, alpha),
                  "labels_needed_human_only": labels_needed(float(dh.delta.std()) if len(dh) > 2 else float("nan"), min_effect, alpha)},
        "agreement": agreement,
        "diagnostics": diagnostics.summarize(diag),
        "slices": table.to_dict("records"),
        "slices_from": "segment" if "name" in sl else "clusters",
        "verdict": verdict,
        "_frames": {"dj": dj, "dh": dh, "diag": diag},
    }


def _verdict(overall: Estimate, judge_only: Estimate | None, table: pd.DataFrame) -> dict:
    if np.isfinite(overall.est):
        if overall.lo > 0:
            head, tone = "B is better", "good"
        elif overall.hi < 0:
            head, tone = "B is worse", "bad"
        else:
            head, tone = "No detectable difference yet", "neutral"
        basis = "human-verified (PPI)"
    elif judge_only is not None:
        head = "B looks better" if judge_only.lo > 0 else "B looks worse" if judge_only.hi < 0 else "No clear difference"
        tone, basis = "neutral", "judge only: not yet verified by humans, may be biased"
    else:
        return {"headline": "Not enough labels yet", "tone": "neutral", "basis": "", "warnings": []}
    warnings = []
    if len(table):
        reg = table[table.status == "regression"]
        sus = table[table.status == "suspected regression"]
        if len(reg):
            warnings.append(f"Confirmed regression on {len(reg)} slice(s) covering {reg.share.sum():.0%} of queries: "
                            + "; ".join(f"“{n}”" for n in reg.name))
        if len(sus):
            warnings.append(f"Judge suspects regressions on {len(sus)} more slice(s) ({sus.share.sum():.0%} of queries); "
                            f"label ~{int(sus.labels_to_confirm.sum())} more queries there to confirm or clear them.")
    return {"headline": head, "tone": tone, "basis": basis, "warnings": warnings}


def examples(ws: Workspace, res: dict, slice_id: int, n: int = 3, show: int = 3) -> list[dict]:
    """Queries in a slice where B lost the most, with both systems' top results."""
    dj, dh = res["_frames"]["dj"], res["_frames"]["dh"]
    sl = ws.slices()
    qs = set(sl[sl.slice == slice_id].query_id)
    src = dh if len(dh[dh.query_id.isin(qs)]) >= n else dj
    worst = src[src.query_id.isin(qs)].sort_values("delta").head(n)
    k = ws.config.k
    la, lb = ranked_lists(ws.run("A"), k), ranked_lists(ws.run("B"), k)
    q = ws.queries().set_index("query_id").text
    c = ws.corpus().set_index("doc_id").text
    grades = pd.concat([ws.judgments(res["judge"]) if res["judge"] else pd.DataFrame(), human_labels(ws)])
    gmap = {(r.query_id, r.doc_id): int(r.grade) for r in grades.itertuples()} if len(grades) else {}
    out = []
    for r in worst.itertuples():
        out.append({
            "query": q.get(r.query_id, r.query_id), "delta": float(r.delta),
            "a": [(str(c.get(d, d))[:160], gmap.get((r.query_id, d))) for d in la.get(r.query_id, [])[:show]],
            "b": [(str(c.get(d, d))[:160], gmap.get((r.query_id, d))) for d in lb.get(r.query_id, [])[:show]],
        })
    return out
