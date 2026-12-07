import json
import random

import pandas as pd
from fastapi.testclient import TestClient

from swapsafe.demo import make_data
from swapsafe.judge import LLMJudge, judge_pool, parse_grade
from swapsafe.online.analysis import summary
from swapsafe.online.service import make_app, team_draft
from swapsafe.retrieval import run_retrieval
from swapsafe.workspace import Config, ModelSpec, Workspace


def _ws(tmp_path, n=150):
    corpus, queries, truth = make_data(3, n)
    ws = Workspace.create(tmp_path / "ws", corpus, queries, Config(ModelSpec("hash", "a"), ModelSpec("hash", "b")))
    run_retrieval(ws)
    return ws, truth


def test_parse_grade():
    assert parse_grade('thinking...\n{"grade": 2}') == 2
    assert parse_grade('{"grade": 1} then {"grade": 3}') == 3
    assert parse_grade("Grade: 0") == 0
    assert parse_grade("no idea") is None


def test_llm_judge_pool_with_fake_backend_and_cache(tmp_path, monkeypatch):
    ws, _ = _ws(tmp_path, 40)
    calls = []

    def fake_call(self, parts):
        calls.append(parts)
        text = " ".join(v for k, v in parts if k == "text")
        return '{"grade": 3}' if "warranty" in text else 'meh {"grade": 0}'

    monkeypatch.setattr(LLMJudge, "_call", fake_call)
    j = LLMJudge("openai:fake-model")
    n = judge_pool(ws, j, workers=4)
    assert n == len(ws.pool()) == len(calls)
    assert judge_pool(ws, j) == 0  # cached
    g = ws.judgments("llm:openai:fake-model")
    assert set(g.grade) <= {0, 3} and len(g) == n


def test_team_draft_properties():
    rng = random.Random(0)
    a, b = [f"d{i}" for i in range(15)], [f"d{i}" for i in reversed(range(15))]
    for _ in range(30):
        out = team_draft(a, b, 10, rng)
        ids = [d for d, _ in out]
        assert len(ids) == len(set(ids)) == 10
        na = sum(t == "A" for _, t in out)
        assert abs(2 * na - 10) <= 1


def test_online_shadow_and_interleave(tmp_path):
    ws, truth = _ws(tmp_path, 120)
    rel = {(q, d) for q, d, g in truth.itertuples(index=False) if g >= 2}
    q = ws.queries()
    for mode in ("shadow", "interleave"):
        c = TestClient(make_app(ws, mode, events=ws.root / f"{mode}.sqlite"))
        assert c.get("/health").json()["mode"] == mode
        for row in q.itertuples():
            r = c.post("/search", json={"query": row.text, "session_id": "s"}).json()
            assert len(r["results"]) == 10
            hit = next((x for x in r["results"] if (row.query_id, x["doc_id"]) in rel), None)
            if hit:
                c.post("/click", json={"request_id": r["request_id"], "doc_id": hit["doc_id"], "position": hit["position"]})
        s = summary(ws.root / f"{mode}.sqlite")
        if mode == "shadow":
            assert s["shadow"]["impressions"] == len(q) and 0 <= s["shadow"]["mean_overlap"] <= 1
            assert s["shadow"]["latency_ms"]["B"]["p50"] > 0
        else:
            il = s["interleaving"]
            assert il["impressions"] == len(q) and il["impressions_with_clicks"] > 0
            assert il["wins_A"] + il["wins_B"] + il["ties"] == il["impressions_with_clicks"]


def test_beir_study_runs_without_judge(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import beir_study

    corpus, queries, truth = make_data(4, 300)
    d = tmp_path / "beir" / "toy"
    (d / "qrels").mkdir(parents=True)
    with open(d / "corpus.jsonl", "w") as fh:
        for r in corpus.itertuples():
            fh.write(json.dumps({"_id": r.doc_id, "title": "", "text": r.text}) + "\n")
    with open(d / "queries.jsonl", "w") as fh:
        for r in queries.itertuples():
            fh.write(json.dumps({"_id": r.query_id, "text": r.text}) + "\n")
    truth.to_csv(d / "qrels" / "test.tsv", sep="\t", index=False, header=["query-id", "corpus-id", "score"])
    names = "jacket,sneakers,backpack,headphones,blender,lamp,tent,kettle,drone,camera"
    cfg = {"k": 10, "datasets": [{"name": "toy", "path": str(d)}],
           "models": [{"id": "weak", "kind": "hash", "name": "a;drop=" + names, "leaderboard": 60.0},
                      {"id": "strong", "kind": "hash", "name": "b", "leaderboard": 50.0},
                      {"id": "strong2", "kind": "hash", "name": "c", "leaderboard": 55.0}]}
    (tmp_path / "study.json").write_text(json.dumps(cfg))
    beir_study.main(["--config", str(tmp_path / "study.json"), "--out", str(tmp_path / "out")])
    pairs = pd.read_csv(tmp_path / "out" / "pairs.csv")
    assert len(pairs) == 3
    weak_vs_strong = pairs[(pairs.A == "weak") & (pairs.B == "strong")].iloc[0]
    assert weak_vs_strong.winner == "B" and bool(weak_vs_strong.leaderboard_wrong)  # leaderboard said A
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert s["pairs"] == 3 and s["leaderboard_wrong_rate"] is not None


def test_openai_compatible_local_server_and_brief_mode(tmp_path, monkeypatch):
    """The real HTTP path, against a fake OpenAI-compatible server (what Ollama/vLLM expose)."""
    import httpx

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((str(request.url), body))
        user = body["messages"][1]["content"]
        assert isinstance(user, str)  # text-only -> plain string, the most compatible form
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"grade": 2}'}}]})

    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    ws, _ = _ws(tmp_path, 20)
    j = LLMJudge("openai:qwen2.5:7b", brief=True)
    j.client = httpx.Client(transport=httpx.MockTransport(handler))
    assert j.source == "llm:openai:qwen2.5:7b+brief" and j.max_tokens == 16
    n = judge_pool(ws, j, workers=2)
    assert n == len(ws.pool()) == len(seen)
    url, body = seen[0]
    assert url == "http://localhost:11434/v1/chat/completions" and body["model"] == "qwen2.5:7b"
    assert "think" not in body["messages"][1]["content"].lower()
    assert set(ws.judgments(j.source).grade) == {2}
