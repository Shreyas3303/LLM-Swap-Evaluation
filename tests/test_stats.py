import numpy as np

from swapsafe.diagnostics import rbo
from swapsafe.metrics import per_query_delta, score
from swapsafe.ppi import benjamini_hochberg, classical, labels_needed, ppi_mean, stratified


def test_classical_matches_mean_and_t_interval():
    y = np.array([0.1, 0.2, 0.3, 0.4])
    e = classical(y)
    assert abs(e.est - 0.25) < 1e-12 and e.lo < 0.25 < e.hi and e.df == 3


def test_ppi_lambda_zero_is_human_only():
    rng = np.random.default_rng(0)
    y, yh, yu = rng.normal(size=50), rng.normal(size=50), rng.normal(size=500)
    e = ppi_mean(y, yh, yu, lam=0.0)
    assert abs(e.est - y.mean()) < 1e-12


def test_ppi_is_unbiased_and_covers_with_a_biased_judge():
    """A judge that is correlated with the truth but shifted by +0.3 must not bias PPI."""
    rng = np.random.default_rng(1)
    covered, covered_judge, widths, widths_h = 0, 0, [], []
    reps, N, n, mu = 400, 2000, 100, 0.1
    for _ in range(reps):
        y_all = mu + rng.normal(0, 1, N)
        yhat_all = 0.8 * y_all + 0.3 + rng.normal(0, 0.4, N)
        lab = rng.choice(N, n, replace=False)
        mask = np.zeros(N, bool)
        mask[lab] = True
        e = ppi_mean(y_all[mask], yhat_all[mask], yhat_all[~mask])
        covered += e.lo <= mu <= e.hi
        j = classical(yhat_all)
        covered_judge += j.lo <= mu <= j.hi
        widths.append(e.hi - e.lo)
        h = classical(y_all[mask])
        widths_h.append(h.hi - h.lo)
    assert 0.92 <= covered / reps <= 0.98
    assert covered_judge / reps < 0.05  # judge-only is confidently wrong
    assert np.mean(widths) < 0.8 * np.mean(widths_h)  # and PPI beats humans-only on width


def test_stratified_combines_by_weight():
    a, b = classical(np.array([0.0, 0.2])), classical(np.array([1.0, 1.2]))
    e = stratified({0: a, 1: b}, {0: 3, 1: 1})
    assert abs(e.est - (0.75 * 0.1 + 0.25 * 1.1)) < 1e-12


def test_bh_and_power():
    q = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5, np.nan]))
    assert np.isnan(q[-1]) and q[0] <= q[2] <= q[1] <= q[3] and abs(q[0] - 0.04) < 1e-12
    assert labels_needed(0.2, 0.02) > labels_needed(0.1, 0.02) > labels_needed(0.1, 0.05) > 0


def test_metrics():
    g = {"a": 3, "b": 1, "c": 0}
    assert score(["a", "b"], g, "ndcg@10") == 1.0
    assert 0 < score(["b", "a"], g, "ndcg@10") < 1
    assert score(["c", "a"], g, "p@2") == 0.5
    assert score(["c", "a"], g, "mrr@10") == 0.5
    assert score(["c", "b"], g, "success@10") == 0.0


def test_per_query_delta_needs_complete_pool():
    import pandas as pd

    ra = pd.DataFrame({"query_id": ["q", "q"], "doc_id": ["a", "b"], "rank": [0, 1], "score": [1, 1]})
    rb = pd.DataFrame({"query_id": ["q", "q"], "doc_id": ["b", "a"], "rank": [0, 1], "score": [1, 1]})
    lab = pd.DataFrame({"query_id": ["q"], "doc_id": ["a"], "grade": [3]})
    assert per_query_delta(ra, rb, lab, 2, "ndcg@2").empty  # b not graded yet
    lab = pd.concat([lab, pd.DataFrame({"query_id": ["q"], "doc_id": ["b"], "grade": [0]})])
    d = per_query_delta(ra, rb, lab, 2, "ndcg@2")
    assert d.delta.iloc[0] < 0


def test_rbo():
    assert abs(rbo(list("abcde"), list("abcde")) - 1) < 1e-9
    assert rbo(list("abcde"), list("vwxyz")) == 0
    assert 0 < rbo(list("abcde"), list("bacde")) < 1
