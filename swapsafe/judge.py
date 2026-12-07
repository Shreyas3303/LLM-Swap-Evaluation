"""LLM relevance judges.

    openai:<model>     OpenAI-compatible chat completions (OpenAI, vLLM, Ollama, Together, Groq, ...)
                       env OPENAI_API_KEY, OPENAI_BASE_URL
    anthropic:<model>  Anthropic Messages API, env ANTHROPIC_API_KEY

Grades on a 0-3 scale (TREC-style graded relevance). Image documents/queries are sent as images,
so a vision model can judge multimodal search too. Every call is cached in judgments.sqlite;
re-running only judges new (query, doc) pairs.

The judge does not need to be accurate for swapsafe's confidence intervals to be valid: PPI uses
human labels to measure and remove the judge's bias. A better judge only makes intervals narrower.
"""

from __future__ import annotations

import base64
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import pandas as pd
from tqdm import tqdm

from swapsafe.workspace import Workspace

log = logging.getLogger(__name__)
PROMPT_VERSION = "v1"

SYSTEM = (
    "You are an expert search-quality rater. You judge how well a single search result satisfies "
    "a user's query. Be strict and consistent; judge only the result shown, not what it might link to."
)

INSTRUCTIONS = """Rate the RESULT for the QUERY on this scale:
3 = perfectly relevant: directly and fully answers or matches what the query is looking for
2 = highly relevant: clearly on topic and useful, but partial or missing some detail
1 = related: about the same general topic, but would not satisfy the user
0 = irrelevant

First think briefly about what the user wants. Then reply with JSON only, on the last line:
{"grade": <0|1|2|3>}"""

# Grade-only variant: no reasoning tokens, ~10x faster on a small local GPU (e.g. Ollama on a Colab T4).
INSTRUCTIONS_BRIEF = INSTRUCTIONS.rsplit("First think", 1)[0] + 'Reply with JSON only: {"grade": <0|1|2|3>}'


def _b64(path: str) -> tuple[str, str]:
    p = Path(path)
    media = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return media, base64.b64encode(p.read_bytes()).decode()


def parse_grade(text: str) -> int | None:
    m = re.findall(r'"grade"\s*:\s*([0-3])', text)
    if m:
        return int(m[-1])
    m = re.findall(r"\b([0-3])\b", text.strip()[-20:])
    return int(m[-1]) if m else None


class LLMJudge:
    def __init__(self, spec: str, max_tokens: int | None = None, temperature: float = 0.0, brief: bool = False):
        self.spec = spec
        self.provider, _, self.model = spec.partition(":")
        if self.provider not in ("openai", "anthropic"):
            raise ValueError("judge must be openai:<model> or anthropic:<model>")
        self.brief = brief
        self.max_tokens = max_tokens or (16 if brief else 300)
        self.temperature = temperature
        self.client = httpx.Client(timeout=300)

    @property
    def source(self) -> str:
        return f"llm:{self.spec}" + ("+brief" if self.brief else "")

    def _content(self, query: str, q_img: str | None, doc: str, d_img: str | None):
        parts: list[tuple[str, str]] = []
        parts.append(("text", f"{INSTRUCTIONS_BRIEF if self.brief else INSTRUCTIONS}\n\nQUERY:"))
        if query:
            parts.append(("text", query))
        if q_img:
            parts.append(("image", q_img))
        parts.append(("text", "RESULT:"))
        if doc:
            parts.append(("text", doc[:4000]))
        if d_img:
            parts.append(("image", d_img))
        return parts

    def _call(self, parts) -> str:  # pragma: no cover - network
        if self.provider == "anthropic":
            content = []
            for kind, v in parts:
                if kind == "text":
                    content.append({"type": "text", "text": v})
                else:
                    media, data = _b64(v)
                    content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
            r = self.client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01"},
                json={"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                      "system": SYSTEM, "messages": [{"role": "user", "content": content}]},
            )
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"])
        if all(kind == "text" for kind, _ in parts):
            content = "\n".join(v for _, v in parts)  # plain string: works with every OpenAI-compatible server
        else:
            content = []
            for kind, v in parts:
                if kind == "text":
                    content.append({"type": "text", "text": v})
                else:
                    media, data = _b64(v)
                    content.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}})
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        r = self.client.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"},
            json={"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                  "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]},
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""

    def grade(self, query: str, doc: str, q_img: str | None = None, d_img: str | None = None) -> tuple[int, str]:
        parts = self._content(query, q_img, doc, d_img)
        last = None
        for attempt in range(6):
            try:
                text = self._call(parts)
                g = parse_grade(text)
                if g is not None:
                    return g, text[-500:]
                last = ValueError(f"unparseable judge output: {text[-200:]!r}")
            except httpx.HTTPStatusError as e:
                last = e
                if e.response.status_code not in (408, 409, 429, 500, 502, 503, 529):
                    raise
            except httpx.TransportError as e:
                last = e
            time.sleep(min(60, 2**attempt))
        raise RuntimeError(f"judge failed after retries: {last}")


def judge_pool(ws: Workspace, judge, workers: int = 8, limit: int | None = None) -> int:
    """Grade every pooled (query, doc) pair the judge hasn't graded yet. Returns how many were graded."""
    pool = ws.pool()
    done = ws.judgments(judge.source)
    if len(done):
        key = set(zip(done.query_id, done.doc_id))
        pool = pool[[(q, d) not in key for q, d in zip(pool.query_id, pool.doc_id)]]
    if limit:
        pool = pool.head(limit)
    if pool.empty:
        return 0
    q = ws.queries().set_index("query_id")
    c = ws.corpus().set_index("doc_id")
    q_img = q.image_path if "image_path" in q else None
    d_img = c.image_path if "image_path" in c else None

    def path_or_none(series, key):
        if series is None:
            return None
        v = series.get(key)
        return str(ws.root / v) if isinstance(v, str) and v else None

    def work(qid, did):
        g, note = judge.grade(q.text.get(qid, ""), c.text.get(did, ""), path_or_none(q_img, qid), path_or_none(d_img, did))
        return qid, did, g, note

    buf, n = [], 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, qid, did) for qid, did in zip(pool.query_id, pool.doc_id)]
        for f in tqdm(as_completed(futs), total=len(futs), desc=f"judging with {judge.source}"):
            try:
                qid, did, g, note = f.result()
            except Exception as e:  # noqa: BLE001 - keep going; failed pairs are retried next run
                log.warning("judge error: %s", e)
                continue
            buf.append((qid, did, judge.source, g, note))
            if len(buf) >= 100:
                ws.add_judgments(buf)
                n += len(buf)
                buf = []
    if buf:
        ws.add_judgments(buf)
        n += len(buf)
    return n


class TableJudge:
    """Grades from a table (e.g. BEIR qrels, or a simulated judge). Unlisted pairs get `default`."""

    def __init__(self, table: pd.DataFrame, source: str, default: int = 0):
        self.lookup = {(str(q), str(d)): int(g) for q, d, g in zip(table.query_id, table.doc_id, table.grade)}
        self.source, self.default = source, default

    def grade(self, query, doc, q_img=None, d_img=None):  # pragma: no cover - not used via text
        raise NotImplementedError

    def apply(self, ws: Workspace, pool: pd.DataFrame | None = None) -> int:
        pool = ws.pool() if pool is None else pool
        rows = [(q, d, self.source, self.lookup.get((q, d), self.default), None) for q, d in zip(pool.query_id, pool.doc_id)]
        ws.add_judgments(rows)
        return len(rows)


def export_for_review(ws: Workspace, source: str, path: Path) -> None:
    """Dump a judge's grades with text, for spot-checking the judge by eye."""
    j = ws.judgments(source)
    q = ws.queries().set_index("query_id").text
    c = ws.corpus().set_index("doc_id").text
    j = j.assign(query=j.query_id.map(q), doc=j.doc_id.map(c).str.slice(0, 500))
    j[["query_id", "doc_id", "grade", "query", "doc", "note"]].to_csv(path, index=False)
    log.info("wrote %s", path)
