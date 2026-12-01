"""A workspace is one comparison of system A (current) vs system B (candidate).

    ws/
      config.json         models, k, judge, ...
      corpus.parquet      doc_id, text [, image_path]
      queries.parquet     query_id, text [, image_path]
      slices.parquet      query_id, slice            (written by `run`)
      runs/A.parquet      query_id, doc_id, rank, score   (top-k)
      runs/B.parquet
      diagnostics.parquet per-query label-free diagnostics
      judgments.sqlite    graded relevance labels from LLM judges and humans
      cache/              embeddings
      report.html, estimate.json
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class ModelSpec:
    """Which embedding model a system uses. kind: st | openai | clip | hash."""

    kind: str
    name: str = ""
    query_prefix: str = ""
    doc_prefix: str = ""
    doc_field: str = "text"  # text | image (image needs a clip model and corpus.image_path)
    batch_size: int = 64
    display: str = ""  # optional short name for reports

    @classmethod
    def parse(cls, spec: str, **kw) -> ModelSpec:
        """'st:BAAI/bge-small-en-v1.5', 'openai:text-embedding-3-small', 'clip:hf-hub:timm/ViT-B-16-SigLIP', 'hash'"""
        kind, _, name = spec.partition(":")
        return cls(kind=kind, name=name, **{k: v for k, v in kw.items() if v is not None})

    @property
    def label(self) -> str:
        if self.display:
            return self.display
        return f"{self.kind}:{self.name}" if self.name else self.kind


@dataclass
class Config:
    model_a: ModelSpec
    model_b: ModelSpec
    k: int = 10  # results per query that users see and that get judged
    metric: str = "ndcg@10"
    judge: str = ""  # e.g. "openai:gpt-4.1-mini" or "anthropic:claude-haiku-4-5"
    n_slices: int = 0  # 0 = automatic
    seed: int = 0
    created_at: float = field(default_factory=time.time)

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        d = dict(d)
        d["model_a"] = ModelSpec(**d["model_a"])
        d["model_b"] = ModelSpec(**d["model_b"])
        return cls(**d)


JUDGMENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS judgments (
    query_id TEXT NOT NULL,
    doc_id   TEXT NOT NULL,
    source   TEXT NOT NULL,     -- 'llm:<model>' or 'human:<annotator>' or 'qrels'
    grade    INTEGER NOT NULL,  -- 0 irrelevant .. 3 perfectly relevant
    note     TEXT,
    ts       REAL NOT NULL,
    PRIMARY KEY (query_id, doc_id, source)
);
CREATE TABLE IF NOT EXISTS label_tasks (
    query_id TEXT PRIMARY KEY,
    slice    INTEGER,
    batch    TEXT NOT NULL,     -- sampling round; each round is uniform within its slices
    ts       REAL NOT NULL
);
"""


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    # ---------------------------------------------------------------- creation
    @classmethod
    def create(cls, root: str | Path, corpus: pd.DataFrame, queries: pd.DataFrame, config: Config) -> Workspace:
        ws = cls(root)
        ws.root.mkdir(parents=True, exist_ok=True)
        for col in ("doc_id", "text"):
            if col not in corpus:
                raise ValueError(f"corpus needs a '{col}' column")
        if "query_id" not in queries or ("text" not in queries and "image_path" not in queries):
            raise ValueError("queries need 'query_id' and 'text' (or 'image_path') columns")
        corpus = corpus.astype({"doc_id": str}).drop_duplicates("doc_id").reset_index(drop=True)
        queries = queries.astype({"query_id": str}).drop_duplicates("query_id").reset_index(drop=True)
        if "text" not in queries:
            queries["text"] = ""
        queries["text"] = queries["text"].fillna("")
        corpus.to_parquet(ws.root / "corpus.parquet", index=False)
        queries.to_parquet(ws.root / "queries.parquet", index=False)
        ws.save_config(config)
        ws.db()  # create tables
        return ws

    # ---------------------------------------------------------------- io
    @property
    def config(self) -> Config:
        return Config.from_dict(json.loads((self.root / "config.json").read_text()))

    def save_config(self, c: Config) -> None:
        (self.root / "config.json").write_text(json.dumps(asdict(c), indent=2))

    def corpus(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "corpus.parquet")

    def queries(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "queries.parquet")

    def run(self, system: str) -> pd.DataFrame:
        return pd.read_parquet(self.root / "runs" / f"{system}.parquet")

    def save_run(self, system: str, run: pd.DataFrame) -> None:
        (self.root / "runs").mkdir(exist_ok=True)
        run.to_parquet(self.root / "runs" / f"{system}.parquet", index=False)

    def slices(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "slices.parquet")

    @property
    def cache_dir(self) -> Path:
        p = self.root / "cache"
        p.mkdir(exist_ok=True)
        return p

    def db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.root / "judgments.sqlite", isolation_level=None, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(JUDGMENTS_SCHEMA)
        return conn

    # ---------------------------------------------------------------- pools & labels
    def pool(self) -> pd.DataFrame:
        """(query_id, doc_id) pairs in the union of A's and B's top-k: everything that needs a grade."""
        k = self.config.k
        a, b = self.run("A"), self.run("B")
        both = pd.concat([a[a["rank"] < k], b[b["rank"] < k]])[["query_id", "doc_id"]]
        return both.drop_duplicates().reset_index(drop=True)

    def add_judgments(self, rows: list[tuple[str, str, str, int, str | None]]) -> None:
        conn = self.db()
        now = time.time()
        conn.executemany(
            "INSERT OR REPLACE INTO judgments (query_id, doc_id, source, grade, note, ts) VALUES (?,?,?,?,?,?)",
            [(q, d, s, int(g), n, now) for q, d, s, g, n in rows],
        )

    def judgments(self, source_prefix: str | None = None) -> pd.DataFrame:
        conn = self.db()
        if source_prefix:
            return pd.read_sql("SELECT * FROM judgments WHERE source LIKE ?", conn, params=(source_prefix + "%",))
        return pd.read_sql("SELECT * FROM judgments", conn)

    def label_tasks(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM label_tasks", self.db())
