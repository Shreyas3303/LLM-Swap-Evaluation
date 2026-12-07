"""swapsafe command line.

    swapsafe demo ws/                                   # synthetic end-to-end example, no API keys
    swapsafe init ws/ --beir data/fiqa --model-a st:BAAI/bge-small-en-v1.5 --model-b st:intfloat/e5-base-v2 \
                      --b-query-prefix "query: " --b-doc-prefix "passage: " --judge openai:gpt-4.1-mini
    swapsafe run ws/          # embed, retrieve top-k with A and B, slice queries, label-free diagnostics
    swapsafe judge ws/        # LLM-grade every pooled result
    swapsafe sample ws/ --n 150    # pick queries for humans (stratified, uniform within slices)
    swapsafe label ws/        # labeling web UI on :8765   (or export-labels / import-labels for a spreadsheet)
    swapsafe report ws/       # verdict + slices + examples -> ws/report.html, ws/estimate.json
    swapsafe gate ws/         # exit 1 if B is not safely better (for CI / release pipelines)
    swapsafe serve ws/ --mode shadow|interleave    # online validation service
    swapsafe online ws/       # analyse online events
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np


def _ws(path):
    from swapsafe.workspace import Workspace

    ws = Workspace(path)
    if not (ws.root / "config.json").exists():
        sys.exit(f"{path} is not a swapsafe workspace (run `swapsafe init` first)")
    return ws


def cmd_init(a):
    import pandas as pd

    from swapsafe.loaders import load_beir, read_table
    from swapsafe.workspace import Config, ModelSpec, Workspace

    if a.beir:
        corpus, queries, qrels = load_beir(a.beir, a.split)
        if a.max_queries and len(queries) > a.max_queries:
            queries = queries.sample(a.max_queries, random_state=0)
    else:
        if not (a.corpus and a.queries):
            sys.exit("give --beir DIR, or --corpus and --queries")
        corpus, queries, qrels = read_table(a.corpus), read_table(a.queries), None
    spec = lambda s, qp, dp, disp, field: ModelSpec.parse(s, query_prefix=qp, doc_prefix=dp, display=disp, doc_field=field)  # noqa: E731
    cfg = Config(
        model_a=spec(a.model_a, a.a_query_prefix, a.a_doc_prefix, a.a_name, a.a_doc_field),
        model_b=spec(a.model_b, a.b_query_prefix, a.b_doc_prefix, a.b_name, a.b_doc_field),
        k=a.k, metric=f"{a.metric}@{a.k}", judge=a.judge or "", n_slices=a.slices,
    )
    ws = Workspace.create(a.workspace, corpus, queries, cfg)
    if qrels is not None:
        pd.DataFrame(qrels).to_parquet(ws.root / "qrels.parquet", index=False)
    print(f"workspace {ws.root}: {len(corpus):,} docs, {len(queries):,} queries; next: swapsafe run {ws.root}")


def cmd_run(a):
    from swapsafe import diagnostics
    from swapsafe.retrieval import run_retrieval

    ws = _ws(a.workspace)
    run_retrieval(ws, a.depth)
    d = diagnostics.per_query(ws.run("A"), ws.run("B"), ws.config.k)
    d.to_parquet(ws.root / "diagnostics.parquet", index=False)
    s = diagnostics.summarize(d)
    print(f"top result changes for {s['top1_changed']:.0%} of queries; "
          f"{s['heavily_changed']:.0%} share less than half their top-{ws.config.k}; "
          f"{len(ws.pool()):,} (query, result) pairs to judge")


def cmd_judge(a):
    from swapsafe.judge import LLMJudge, judge_pool

    ws = _ws(a.workspace)
    spec = a.judge or ws.config.judge
    if not spec:
        sys.exit("no judge: pass --judge openai:<model> or anthropic:<model>")
    n = judge_pool(ws, LLMJudge(spec, brief=a.brief), workers=a.workers, limit=a.limit)
    print(f"graded {n:,} new pairs with {spec}")


def cmd_sample(a):
    from swapsafe.labeling import sample_queries

    ws = _ws(a.workspace)
    s = sample_queries(ws, a.n, a.slice)
    print(f"added {len(s)} queries to label (batch {s.batch.iloc[0] if len(s) else '-'}); "
          f"next: swapsafe label {ws.root}   or   swapsafe export-labels {ws.root} labels.csv")


def cmd_label(a):
    import uvicorn

    from swapsafe.labeling import make_app

    ws = _ws(a.workspace)
    print(f"labeling UI on http://localhost:{a.port}  (annotator: {a.annotator})")
    uvicorn.run(make_app(ws, a.annotator), host=a.host, port=a.port, log_level="warning")


def cmd_export(a):
    from swapsafe.labeling import export_csv

    n = export_csv(_ws(a.workspace), Path(a.out))
    print(f"wrote {n} rows to {a.out}; fill the grade column with 0-3")


def cmd_import(a):
    from swapsafe.labeling import import_csv

    n = import_csv(_ws(a.workspace), Path(a.file), a.annotator)
    print(f"imported {n} grades")


def _analyze(a):
    from swapsafe.analysis import analyze

    ws = _ws(a.workspace)
    res = analyze(ws, a.judge_source, a.metric, alpha=a.alpha, fdr=a.fdr, min_effect=a.min_effect)
    return ws, res


def cmd_report(a):
    from swapsafe import report

    ws, res = _analyze(a)
    path = report.write(ws, res)
    o = res["overall"]["ppi"]
    v = res["verdict"]
    print(f"{v['headline']}: {res['metric']} {o['est']:+.4f} [{o['lo']:+.4f}, {o['hi']:+.4f}]  ({v['basis']})")
    for w in v["warnings"]:
        print("  ! " + w)
    print(f"report: {path}")


def cmd_gate(a):
    ws, res = _analyze(a)
    o = res["overall"]["ppi"]
    reg = [s for s in res["slices"] if s["status"] == "regression"]
    reg_share = sum(s["share"] for s in reg)
    reasons = []
    if not np.isfinite(o["lo"]):
        reasons.append("no human-verified estimate yet")
    elif o["lo"] <= a.min_gain:
        reasons.append(f"lower bound {o['lo']:+.4f} is not above {a.min_gain:+.4f}")
    if reg_share > a.max_regression_share:
        reasons.append(f"confirmed regressions on {reg_share:.0%} of queries (> {a.max_regression_share:.0%}): "
                       + ", ".join(s["name"] for s in reg))
    out = {"pass": not reasons, "reasons": reasons, "estimate": o, "regressed_share": reg_share}
    print(json.dumps(out, indent=2, default=float))
    return 0 if not reasons else 1


def cmd_demo(a):
    from swapsafe import report
    from swapsafe.analysis import analyze
    from swapsafe.demo import build_demo

    ws = build_demo(a.workspace, seed=a.seed, n_labels=a.labels)
    res = analyze(ws)
    path = report.write(ws, res)
    o, j = res["overall"]["ppi"], res["overall"]["judge_only"]
    print(f"judge alone says {j['est']:+.3f} [{j['lo']:+.3f}, {j['hi']:+.3f}]; "
          f"with {res['human_labeled_queries']} human labels (PPI): {o['est']:+.3f} [{o['lo']:+.3f}, {o['hi']:+.3f}]")
    print(f"{res['verdict']['headline']}. " + " ".join(res["verdict"]["warnings"]))
    print(f"report: {path}")


def cmd_serve(a):
    import uvicorn

    from swapsafe.online.service import make_app

    ws = _ws(a.workspace)
    uvicorn.run(make_app(ws, a.mode), host=a.host, port=a.port, log_level="warning")


def cmd_online(a):
    from swapsafe.online.analysis import summary

    ws = _ws(a.workspace)
    print(json.dumps(summary(Path(a.events) if a.events else ws.root / "events.sqlite"), indent=2, default=float))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="swapsafe", description="Compare two retrieval systems safely.")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="create a workspace")
    s.add_argument("workspace")
    s.add_argument("--beir", help="BEIR-format dataset directory")
    s.add_argument("--split", default="test")
    s.add_argument("--max-queries", type=int, default=0)
    s.add_argument("--corpus")
    s.add_argument("--queries")
    s.add_argument("--model-a", required=True)
    s.add_argument("--model-b", required=True)
    for side in ("a", "b"):
        s.add_argument(f"--{side}-query-prefix")
        s.add_argument(f"--{side}-doc-prefix")
        s.add_argument(f"--{side}-name", help="short display name")
        s.add_argument(f"--{side}-doc-field", choices=["text", "image"], help="embed documents' text or image_path")
    s.add_argument("--k", type=int, default=10)
    s.add_argument("--metric", default="ndcg", choices=["ndcg", "p", "mrr", "success"])
    s.add_argument("--judge")
    s.add_argument("--slices", type=int, default=0, help="number of query slices (0 = auto)")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("run", help="embed, retrieve, slice, diagnose")
    s.add_argument("workspace")
    s.add_argument("--depth", type=int, default=100)
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("judge", help="LLM-grade pooled results")
    s.add_argument("workspace")
    s.add_argument("--judge")
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--limit", type=int)
    s.add_argument("--brief", action="store_true", help="grade-only prompt (no reasoning): much faster on small local models")
    s.set_defaults(fn=cmd_judge)

    s = sub.add_parser("sample", help="choose queries for human labeling")
    s.add_argument("workspace")
    s.add_argument("--n", type=int, default=150)
    s.add_argument("--slice", type=int, help="follow-up round inside one slice")
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("label", help="labeling web UI")
    s.add_argument("workspace")
    s.add_argument("--annotator", default="me")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(fn=cmd_label)

    s = sub.add_parser("export-labels", help="labeling spreadsheet")
    s.add_argument("workspace")
    s.add_argument("out")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("import-labels", help="import a filled-in labeling spreadsheet")
    s.add_argument("workspace")
    s.add_argument("file")
    s.add_argument("--annotator", default="me")
    s.set_defaults(fn=cmd_import)

    for name, fn, help_ in (("report", cmd_report, "write report.html"), ("gate", cmd_gate, "pass/fail for CI")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("workspace")
        s.add_argument("--judge-source")
        s.add_argument("--metric")
        s.add_argument("--alpha", type=float, default=0.05)
        s.add_argument("--fdr", type=float, default=0.10)
        s.add_argument("--min-effect", type=float, default=0.02)
        if name == "gate":
            s.add_argument("--min-gain", type=float, default=0.0, help="B must beat A by at least this (lower bound)")
            s.add_argument("--max-regression-share", type=float, default=0.0)
        s.set_defaults(fn=fn)

    s = sub.add_parser("demo", help="synthetic end-to-end example")
    s.add_argument("workspace")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--labels", type=int, default=150)
    s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("serve", help="online validation service")
    s.add_argument("workspace")
    s.add_argument("--mode", default="shadow", choices=["shadow", "interleave", "a", "b"])
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("online", help="analyse online events")
    s.add_argument("workspace")
    s.add_argument("--events")
    s.set_defaults(fn=cmd_online)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    rc = a.fn(a)
    return rc if isinstance(rc, int) else 0


if __name__ == "__main__":
    sys.exit(main())
