"""End to end on the synthetic help-center problem, where the true answer is known."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from swapsafe.analysis import analyze
from swapsafe.cli import main
from swapsafe.demo import build_demo, make_data
from swapsafe.labeling import export_csv, import_csv, make_app, pending, sample_queries
from swapsafe.metrics import per_query_delta
from swapsafe.workspace import Workspace


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    ws = build_demo(tmp_path_factory.mktemp("demo") / "ws", n_queries=900, n_labels=150)
    return ws, analyze(ws)


def _truth(ws):
    truth = pd.read_parquet(ws.root / "truth_qrels.parquet")
    tl = ws.pool().merge(truth, how="left", on=["query_id", "doc_id"]).fillna({"grade": 0}).astype({"grade": int})
    return per_query_delta(ws.run("A"), ws.run("B"), tl, 10, "ndcg@10").merge(ws.slices(), on="query_id")


def test_demo_finds_the_truth_the_judge_misses(demo):
    ws, res = demo
    true = _truth(ws).delta.mean()
    ppi, judge = res["overall"]["ppi"], res["overall"]["judge_only"]
    assert true > 0.1
    assert ppi["lo"] <= true <= ppi["hi"] and ppi["lo"] > 0
    assert not (judge["lo"] <= true <= judge["hi"])  # the lenient judge alone gets it wrong
    assert res["verdict"]["headline"] == "B is better"


def test_demo_flags_only_the_warranty_slice(demo):
    _, res = demo
    sl = {s["name"]: s["status"] for s in res["slices"]}
    assert sl["warranty"] == "regression"
    assert all(v != "regression" for k, v in sl.items() if k != "warranty")
    assert any("warranty" in w for w in res["verdict"]["warnings"])


def test_report_and_gate(demo, tmp_path):
    ws, _ = demo
    assert main(["report", str(ws.root)]) == 0
    html = (ws.root / "report.html").read_text()
    assert "warranty" in html and "<svg" in html and "B is better" in html
    assert (ws.root / "estimate.json").exists()
    assert main(["gate", str(ws.root)]) == 1  # regression on 10% of queries
    assert main(["gate", str(ws.root), "--max-regression-share", "0.5"]) == 0


def test_sampling_is_stratified_and_never_repeats(tmp_path):
    corpus, queries, _ = make_data(0, 400)
    from swapsafe.retrieval import run_retrieval
    from swapsafe.workspace import Config, ModelSpec

    ws = Workspace.create(tmp_path / "ws", corpus, queries, Config(ModelSpec("hash", "a"), ModelSpec("hash", "b")))
    run_retrieval(ws)
    s1 = sample_queries(ws, 40, seed=1)
    assert len(s1) >= 40 and s1.slice.nunique() == ws.slices().slice.nunique()
    s2 = sample_queries(ws, 10, slice_id=int(s1.slice.iloc[0]), seed=2)
    assert set(s2.slice) == {int(s1.slice.iloc[0])}
    assert not set(s1.query_id) & set(s2.query_id)

    # spreadsheet round trip
    path = tmp_path / "labels.csv"
    n = export_csv(ws, path)
    df = pd.read_csv(path, dtype=str)
    assert n == len(df) and {"query", "result", "grade"} <= set(df.columns)
    df["grade"] = 1
    df.to_csv(path, index=False)
    assert import_csv(ws, path, "alice") == n
    assert pending(ws).empty


def test_labeling_ui(tmp_path):
    corpus, queries, _ = make_data(1, 200)
    from swapsafe.retrieval import run_retrieval
    from swapsafe.workspace import Config, ModelSpec

    ws = Workspace.create(tmp_path / "ws", corpus, queries, Config(ModelSpec("hash", "a"), ModelSpec("hash", "b")))
    run_retrieval(ws)
    sample_queries(ws, 3, min_per_slice=0)
    c = TestClient(make_app(ws, "bob"))
    assert "swapsafe" in c.get("/").text
    seen = 0
    while True:
        t = c.get("/api/next").json()
        if t["done"]:
            break
        assert 0 < len(t["results"]) <= 20
        assert c.post("/api/label", json={"query_id": t["query_id"], "grades": {r["doc_id"]: 2 for r in t["results"]}}).json()["ok"]
        seen += 1
        assert seen < 50
    assert seen == len(ws.label_tasks())
    assert c.post("/api/label", json={"query_id": "x", "grades": {"d": 7}}).status_code == 422
    assert set(ws.judgments("human:").source) == {"human:bob"}


def test_cli_init_run_on_csv(tmp_path):
    corpus, queries, _ = make_data(2, 200)
    corpus.to_csv(tmp_path / "c.csv", index=False)
    queries.drop(columns="segment").to_csv(tmp_path / "q.csv", index=False)
    ws = tmp_path / "ws"
    assert main(["init", str(ws), "--corpus", str(tmp_path / "c.csv"), "--queries", str(tmp_path / "q.csv"),
                 "--model-a", "hash:a", "--model-b", "hash:b", "--slices", "4"]) == 0
    assert main(["run", str(ws)]) == 0
    w = Workspace(ws)
    assert w.slices().slice.nunique() == 4  # no segment column -> k-means
    assert len(w.pool()) > 0 and (ws / "diagnostics.parquet").exists()
    assert main(["report", str(ws)]) == 0  # no labels yet: must still render
    assert "Not enough labels" in (ws / "report.html").read_text() or "judge" in (ws / "report.html").read_text()
