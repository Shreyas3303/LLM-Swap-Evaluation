"""Prediction-powered inference (PPI++) for "how much better is B than A?".

Setup: N queries. For every query an LLM judge gives a predicted per-query difference
D̂_i = m_B - m_A (computed from judge grades). For a random subset of n queries, humans give the
true difference D_i. We want the mean of D over all queries.

* judge-only  mean(D̂)            narrow, but biased by whatever the judge gets wrong
* human-only  mean(D_L)           unbiased, but wide with a few hundred labels
* PPI++       mean(D_L) + λ·(mean(D̂_U) − mean(D̂_L))
              unbiased for any judge (the human sample measures and cancels the judge's bias),
              and narrower than human-only whenever the judge is informative. λ is tuned to
              minimise variance (Angelopoulos, Duchi & Zrnic 2023, "PPI++"); λ = 0 recovers
              human-only, so PPI++ is never worse than not using the judge, asymptotically.

Prior work applying PPI to IR evaluation: Oosterhuis et al. (KDD 2024); for RAG: ARES
(Saad-Falcon et al., 2024). swapsafe applies it to *paired* system comparisons, per query slice,
with stratified sampling and multiple-testing control, as a practitioner tool.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass
class Estimate:
    method: str
    est: float
    se: float
    lo: float
    hi: float
    n_labeled: int
    n_total: int
    lam: float | None = None
    df: float | None = None

    @property
    def p_value(self) -> float:
        if not np.isfinite(self.se) or self.se <= 0:
            return float("nan") if not np.isfinite(self.est) else (0.0 if self.est != 0 else 1.0)
        z = self.est / self.se
        if self.df and self.df < 200:
            return float(2 * stats.t.sf(abs(z), self.df))
        return float(2 * stats.norm.sf(abs(z)))

    def to_dict(self) -> dict:
        return asdict(self) | {"p_value": self.p_value}


def _crit(alpha: float, df: float | None) -> float:
    if df is not None and df < 200:
        return float(stats.t.ppf(1 - alpha / 2, max(df, 1)))
    return float(stats.norm.ppf(1 - alpha / 2))


def _var(x: np.ndarray) -> float:
    return float(np.var(x, ddof=1)) if len(x) > 1 else float("nan")


def classical(y: np.ndarray, alpha: float = 0.05, method: str = "human-only", n_total: int | None = None) -> Estimate:
    y = np.asarray(y, float)
    n = len(y)
    m = float(y.mean()) if n else float("nan")
    se = float(np.sqrt(_var(y) / n)) if n > 1 else float("nan")
    df = n - 1 if n > 1 else None
    c = _crit(alpha, df)
    return Estimate(method, m, se, m - c * se, m + c * se, n if method == "human-only" else 0, n_total or n, df=df)


def judge_only(yhat_all: np.ndarray, alpha: float = 0.05) -> Estimate:
    e = classical(yhat_all, alpha, method="judge-only")
    e.n_labeled = 0
    return e


def ppi_mean(y_lab: np.ndarray, yhat_lab: np.ndarray, yhat_unl: np.ndarray, alpha: float = 0.05, lam: float | None = None) -> Estimate:
    """PPI++ estimate of E[Y] from n labeled (Y, Ŷ) pairs and N unlabeled Ŷ."""
    y_lab, yhat_lab, yhat_unl = (np.asarray(a, float) for a in (y_lab, yhat_lab, yhat_unl))
    n, N = len(y_lab), len(yhat_unl)
    if n < 2:
        return Estimate("ppi", float("nan"), float("nan"), float("nan"), float("nan"), n, n + N)
    if N < 2:
        e = classical(y_lab, alpha, n_total=n + N)
        e.method = "ppi"
        return e
    if lam is None:
        v = _var(yhat_lab)
        cov = float(np.cov(y_lab, yhat_lab, ddof=1)[0, 1])
        lam = 0.0 if v <= 1e-12 else float(np.clip(cov / ((1 + n / N) * v), 0.0, 1.0))
    est = float(y_lab.mean() + lam * (yhat_unl.mean() - yhat_lab.mean()))
    var_l = _var(y_lab - lam * yhat_lab) / n
    var_u = lam**2 * _var(yhat_unl) / N
    se = float(np.sqrt(var_l + var_u))
    df = _satterthwaite([(var_l, n - 1), (var_u, N - 1)])
    c = _crit(alpha, df)
    return Estimate("ppi", est, se, est - c * se, est + c * se, n, n + N, lam=lam, df=df)


def _satterthwaite(parts: list[tuple[float, int]]) -> float | None:
    num = sum(v for v, _ in parts) ** 2
    den = sum(v**2 / d for v, d in parts if d > 0 and v > 0)
    return float(num / den) if den > 0 else None


def stratified(per_stratum: dict, weights: dict, alpha: float = 0.05, method: str = "ppi") -> Estimate:
    """Combine per-stratum estimates: est = Σ w_s est_s, var = Σ w_s² se_s²."""
    keys = [s for s in per_stratum if np.isfinite(per_stratum[s].est)]
    wsum = sum(weights[s] for s in keys)
    if not keys or wsum == 0:
        return Estimate(method, float("nan"), float("nan"), float("nan"), float("nan"), 0, 0)
    w = {s: weights[s] / wsum for s in keys}
    est = sum(w[s] * per_stratum[s].est for s in keys)
    parts = [(w[s] ** 2 * per_stratum[s].se ** 2, int(per_stratum[s].df or 1)) for s in keys if np.isfinite(per_stratum[s].se)]
    var = sum(v for v, _ in parts)
    se = float(np.sqrt(var))
    df = _satterthwaite(parts)
    c = _crit(alpha, df)
    return Estimate(method, float(est), se, est - c * se, est + c * se,
                    sum(per_stratum[s].n_labeled for s in keys), sum(per_stratum[s].n_total for s in keys), df=df)


def labels_needed(resid_sd: float, min_effect: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Labeled queries needed to detect a mean difference of `min_effect` with the given power.

    resid_sd is the SD of (D - λD̂) on labeled queries (the part of the human signal the judge
    doesn't explain); with no judge it is just SD(D).
    """
    if not np.isfinite(resid_sd) or min_effect <= 0:
        return -1
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil((z * resid_sd / min_effect) ** 2))


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """BH-adjusted p-values (q-values); NaNs stay NaN."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    adj = pv[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(adj, 0, 1)
    q[ok] = out
    return q
