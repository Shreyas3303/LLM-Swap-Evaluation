"""Read corpora and queries from common formats.

* BEIR layout: corpus.jsonl, queries.jsonl, qrels/<split>.tsv  (https://github.com/beir-cellar/beir)
* any table: .parquet / .csv / .jsonl with doc_id,text  and  query_id,text
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix in (".jsonl", ".json"):
        return pd.read_json(path, lines=path.suffix == ".jsonl")
    if path.suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    raise ValueError(f"unsupported file type: {path}")


def load_beir(root: str | Path, split: str = "test") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (corpus, queries restricted to the split's qrels, qrels[query_id, doc_id, grade])."""
    root = Path(root)
    docs = []
    with open(root / "corpus.jsonl", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            title = d.get("title") or ""
            docs.append({"doc_id": str(d["_id"]), "text": (title + "\n" + d.get("text", "")).strip()})
    qs = []
    with open(root / "queries.jsonl", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            qs.append({"query_id": str(d["_id"]), "text": d["text"]})
    qrels = pd.read_csv(root / "qrels" / f"{split}.tsv", sep="\t", dtype=str)
    qrels.columns = ["query_id", "doc_id", "grade"][: len(qrels.columns)]
    qrels["grade"] = qrels["grade"].astype(int)
    queries = pd.DataFrame(qs)
    queries = queries[queries.query_id.isin(set(qrels.query_id))].reset_index(drop=True)
    return pd.DataFrame(docs), queries, qrels
