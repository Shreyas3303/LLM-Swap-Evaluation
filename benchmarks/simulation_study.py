"""Simulation study: are swapsafe's intervals honest, and how many labels do they save?

Uses the demo's help-center search problem, where the true answer is known (B is +0.16 NDCG@10
better overall but −0.5 on warranty questions). Each replication draws a fresh noisy LLM judge
and a fresh human sample, then estimates the overall difference three ways:

    judge-only   every query graded by the LLM judge, no humans
    human-only   n human-labeled queries
    PPI          both (swapsafe)

and records whether each 95% interval contains the truth (coverage), its width, and whether the
warranty regression was flagged (power) and how often a healthy slice was wrongly flagged.

    python benchmarks/simulation_study.py --reps 300 --out results/
Runs in a few minutes on a laptop. No API keys.
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from swapsafe.demo import build_demo
from swapsafe.ppi import benjamini_hochberg, classical, ppi_mean, stratified

JUDGES = {  # name: (flip probability, lenient upgrade probability for grade-1 results)
    "good judge": (0.10, 0.0),
    "noisy judge": (0.30, 0.0),
    "lenient judge (biased)": (0.15, 0.5),
    "very lenient + noisy": (0.30, 0.8),
}
HUMAN_FLIP = 0.05
LABELS = [50, 100, 200, 400]


class Fast:
    """Vectorised NDCG@10 for both systems over a fixed pool, for any label assignment."""

    def __init__(self, ws, k=10):
        pool = ws.pool()
        self.qids = sorted(pool.query_id.unique())
        qpos = {q: i for i, q in enumerate(self.qids)}
        pool = pool.assign(qi=pool.query_id.map(qpos))
        pool["pi"] = pool.groupby("qi").cumcount()
        self.P = int(pool.pi.max()) + 1
        self.pairs = pool
        self.pos = {(q, d): (qi, pi) for q, d, qi, pi in zip(pool.query_id, pool.doc_id, pool.qi, pool.pi)}
        self.valid = np.zeros((len(self.qids), self.P), bool)
        self.valid[pool.qi, pool.pi] = True
        disc = 1 / np.log2(np.arange(k) + 2)
        self.disc = disc

        def idx(run):
            r = run[run["rank"] < k]
            M = np.full((len(self.qids), k), -1)
            for q, d, rk in zip(r.query_id, r.doc_id, r["rank"]):
                qi, pi = self.pos[(q, d)]
                M[qi, rk] = pi
            return M

        self.A, self.B = idx(ws.run("A")), idx(ws.run("B"))

    def grades_from(self, lookup: dict, flip: float, lenient: float, rng: random.Random) -> np.ndarray:
        G = np.zeros((len(self.qids), self.P), np.int64)
        for q, d, qi, pi in zip(self.pairs.query_id, self.pairs.doc_id, self.pairs.qi, self.pairs.pi):
            g = lookup.get((q, d), 0)
            if g == 1 and rng.random() < lenient:
                g = 2
            if rng.random() < flip:
                g = min(3, max(0, g + rng.choice((-1, 1))))
            G[qi, pi] = g
        return G

    def ndcg(self, G: np.ndarray, M: np.ndarray) -> np.ndarray:
        gain = np.where(M >= 0, 2.0 ** np.take_along_axis(G, np.clip(M, 0, None), 1) - 1, 0.0)
        dcg = (gain * self.disc).sum(1)
        ideal = -np.sort(-np.where(self.valid, 2.0**G - 1, 0.0), axis=1)[:, : len(self.disc)]
        idcg = (ideal * self.disc).sum(1)
        return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)

    def delta(self, G):
        return self.ndcg(G, self.B) - self.ndcg(G, self.A)


def stratified_sample(slices: np.ndarray, n: int, rng: np.random.Generator, min_per: int = 2) -> np.ndarray:
    out = []
    ids, counts = np.unique(slices, return_counts=True)
    raw = counts / counts.sum() * n
    alloc = np.maximum(min_per, np.floor(raw)).astype(int)
    for i in np.argsort(-(raw - np.floor(raw)))[: max(0, n - alloc.sum())]:
        alloc[i] += 1
    for s, m in zip(ids, alloc):
        members = np.flatnonzero(slices == s)
        out.append(rng.choice(members, min(m, len(members)), replace=False))
    return np.concatenate(out)


def one_rep(fast, truth_lookup, slices, true_delta, true_slice, judge, n, seed, alpha=0.05, fdr=0.10):
    rng_py = random.Random(seed)
    rng = np.random.default_rng(seed)
    flip, lenient = JUDGES[judge]
    Dj = fast.delta(fast.grades_from(truth_lookup, flip, lenient, rng_py))
    Dh_all = fast.delta(fast.grades_from(truth_lookup, HUMAN_FLIP, 0.0, rng_py))
    lab = stratified_sample(slices, n, rng)
    is_lab = np.zeros(len(slices), bool)
    is_lab[lab] = True
    ids, sizes = np.unique(slices, return_counts=True)
    w = dict(zip(ids, sizes))
    per_p, per_h, rows = {}, {}, []
    for s in ids:
        m = slices == s
        L, U = m & is_lab, m & ~is_lab
        per_p[s] = ppi_mean(Dh_all[L], Dj[L], Dj[U], alpha)
        per_h[s] = classical(Dh_all[L], alpha)
        rows.append((s, per_p[s].est, per_p[s].p_value))
    est = {
        "judge-only": classical(Dj, alpha, method="judge-only"),
        "human-only": stratified(per_h, w, alpha, "human-only"),
        "ppi": stratified(per_p, w, alpha, "ppi"),
    }
    out = []
    for method, e in est.items():
        out.append({"judge": judge, "n": n, "method": method, "est": e.est, "width": e.hi - e.lo,
                    "covered": bool(e.lo <= true_delta <= e.hi),
                    "right_decision": bool((e.lo > 0) == (true_delta > 0) and (e.hi < 0) == (true_delta < 0))})
    # slice flags (PPI, BH across slices), like `swapsafe report`
    q = benjamini_hochberg(np.array([r[2] for r in rows]))
    flagged_neg = {r[0] for r, qq in zip(rows, q) if qq < fdr and r[1] < 0}
    truly_neg = {s for s, d in true_slice.items() if d < -0.05}
    out.append({"judge": judge, "n": n, "method": "slices",
                "regression_found": bool(truly_neg <= flagged_neg),
                "false_flags": len(flagged_neg - truly_neg)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        ws = build_demo(Path(tmp) / "ws", n_labels=10)
        fast = Fast(ws)
        truth = pd.read_parquet(ws.root / "truth_qrels.parquet")
        lookup = {(q, d): g for q, d, g in truth.itertuples(index=False)}
        sl = ws.slices().set_index("query_id").slice
        slices = sl.loc[fast.qids].to_numpy()
        names = ws.slices().drop_duplicates("slice").set_index("slice").name.to_dict()
    G_true = fast.grades_from(lookup, 0.0, 0.0, random.Random(0))
    D_true = fast.delta(G_true)
    true_delta = float(D_true.mean())
    true_slice = {s: float(D_true[slices == s].mean()) for s in np.unique(slices)}
    print(f"true Δ ndcg@10 = {true_delta:+.4f}; per slice: " + ", ".join(f"{names[s]} {d:+.3f}" for s, d in true_slice.items()))

    rows = []
    for judge in JUDGES:
        for n in LABELS:
            for r in range(a.reps):
                rows += one_rep(fast, lookup, slices, true_delta, true_slice, judge, n, seed=hash((judge, n, r)) % (2**31))
        print(f"  {judge} done ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    est = df[df.method != "slices"].groupby(["judge", "n", "method"]).agg(
        coverage=("covered", "mean"), width=("width", "mean"), bias=("est", lambda x: x.mean() - true_delta),
        right_decision=("right_decision", "mean")).reset_index()
    sli = df[df.method == "slices"].groupby(["judge", "n"]).agg(
        warranty_found=("regression_found", "mean"), false_flags_per_run=("false_flags", "mean")).reset_index()
    est.to_csv(a.out / "simulation_estimators.csv", index=False)
    sli.to_csv(a.out / "simulation_slices.csv", index=False)
    summary = {"true_delta": true_delta, "true_slices": {names[s]: d for s, d in true_slice.items()},
               "reps": a.reps, "judges": JUDGES, "human_flip": HUMAN_FLIP, "seconds": round(time.time() - t0)}
    (a.out / "simulation_summary.json").write_text(json.dumps(summary, indent=2))
    print(est.round(3).to_string())
    print(sli.round(3).to_string())
    plot(est, sli, a.out)


def plot(est: pd.DataFrame, sli: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"judge-only": "#a16207", "human-only": "#57534e", "ppi": "#1d4ed8"}
    judges = list(JUDGES)
    fig, axes = plt.subplots(2, len(judges), figsize=(4 * len(judges), 6.4), sharex=True)
    for j, judge in enumerate(judges):
        e = est[est.judge == judge]
        for m, c in colors.items():
            part = e[e.method == m]
            axes[0, j].plot(part.n, part.coverage, "o-", color=c, label=m)
            axes[1, j].plot(part.n, part.width, "o-", color=c, label=m)
        axes[0, j].axhline(0.95, color="#a8a29e", ls="--", lw=1)
        axes[0, j].set_ylim(-0.02, 1.02)
        axes[0, j].set_title(judge, fontsize=11)
        axes[1, j].set_xlabel("human-labeled queries")
        for ax in axes[:, j]:
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("coverage of 95% interval")
    axes[1, 0].set_ylabel("interval width (NDCG@10)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Judge-only intervals are narrow but usually miss the truth; PPI is near 95% coverage from ~100 labels and narrower than humans alone",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "simulation.png", dpi=150)


if __name__ == "__main__":
    main()
