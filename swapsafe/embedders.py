"""Embedding backends. Every embedder returns L2-normalised float32 rows.

    st:<hf model>        sentence-transformers (local; pip install swapsafe[st])
    openai:<model>       any OpenAI-compatible /v1/embeddings endpoint (OpenAI, vLLM, Ollama, Together, ...)
                         env: OPENAI_API_KEY, OPENAI_BASE_URL (default https://api.openai.com/v1)
    clip:<open_clip id>  image+text models, e.g. clip:hf-hub:timm/ViT-B-16-SigLIP (pip install swapsafe[clip])
    hash                 deterministic bag-of-words hashing; for tests and demos only

Embeddings are cached on disk per (model spec, input fingerprint), so re-running a comparison or
adding a third model never re-embeds the corpus.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from swapsafe.workspace import ModelSpec


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class Embedder(Protocol):
    def embed_texts(self, texts: list[str], is_query: bool) -> np.ndarray: ...
    def embed_images(self, paths: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Signed feature hashing of words and bigrams. `salt` gives a different 'model'; `drop` makes it
    ignore some words and `alias` makes it confuse one word for another, which lets the demo and
    tests build two systems with known strengths and weaknesses."""

    STOP = frozenset("a an the for my of to in on and or is it how does do what with your help work".split())

    def __init__(self, dim: int = 512, salt: str = "", drop: frozenset[str] = frozenset(), alias: dict | None = None):
        self.dim, self.salt, self.drop, self.alias = dim, salt, drop, alias or {}

    def embed_texts(self, texts, is_query):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            raw = re.findall(r"[a-z0-9]+", t.lower())
            words = (self.alias.get(w, w) for w in raw) if is_query else raw  # alias = misreads queries
            toks = [w for w in words if w not in self.drop and w not in self.STOP]
            for tok in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
                h = int(hashlib.md5((self.salt + tok).encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return l2norm(out)

    def embed_images(self, paths):
        raise ValueError("hash embedder has no image support")


class SentenceTransformerEmbedder:  # pragma: no cover - needs model download
    def __init__(self, spec: ModelSpec, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self.model = SentenceTransformer(spec.name, device=device, trust_remote_code=False)

    def embed_texts(self, texts, is_query):
        prefix = self.spec.query_prefix if is_query else self.spec.doc_prefix
        return l2norm(
            self.model.encode([prefix + t for t in texts], batch_size=self.spec.batch_size,
                              normalize_embeddings=True, show_progress_bar=len(texts) > 5000)
        )

    def embed_images(self, paths):
        raise ValueError(f"{self.spec.label} is a text model")


class OpenAIEmbedder:  # pragma: no cover - needs network
    def __init__(self, spec: ModelSpec):
        import httpx

        self.spec = spec
        self.url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/embeddings"
        self.client = httpx.Client(timeout=120, headers={"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"})

    def embed_texts(self, texts, is_query):
        prefix = self.spec.query_prefix if is_query else self.spec.doc_prefix
        out = []
        bs = max(1, min(self.spec.batch_size, 256))
        for i in range(0, len(texts), bs):
            batch = [prefix + (t or " ")[:8000] for t in texts[i : i + bs]]
            for attempt in range(6):
                r = self.client.post(self.url, json={"model": self.spec.name, "input": batch})
                if r.status_code in (429, 500, 502, 503) and attempt < 5:
                    time.sleep(2**attempt)
                    continue
                r.raise_for_status()
                break
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            out.append(np.array([d["embedding"] for d in data], np.float32))
        return l2norm(np.concatenate(out))

    def embed_images(self, paths):
        raise ValueError(f"{self.spec.label} is a text model")


class OpenClipEmbedder:  # pragma: no cover - needs model download
    def __init__(self, spec: ModelSpec, device: str | None = None):
        import open_clip
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.spec = spec
        self.model, self.preprocess = open_clip.create_model_from_pretrained(spec.name)
        self.tokenizer = open_clip.get_tokenizer(spec.name)
        self.model.eval().to(self.device)

    def embed_texts(self, texts, is_query):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.spec.batch_size):
                tok = self.tokenizer(texts[i : i + self.spec.batch_size]).to(self.device)
                out.append(self.model.encode_text(tok, normalize=True).float().cpu().numpy())
        return l2norm(np.concatenate(out))

    def embed_images(self, paths):
        from PIL import Image

        out = []
        with self.torch.no_grad():
            for i in range(0, len(paths), self.spec.batch_size):
                ims = [self.preprocess(Image.open(p).convert("RGB")) for p in paths[i : i + self.spec.batch_size]]
                out.append(self.model.encode_image(self.torch.stack(ims).to(self.device), normalize=True).float().cpu().numpy())
        return l2norm(np.concatenate(out))


def load_embedder(spec: ModelSpec) -> Embedder:
    if spec.kind == "hash":
        # name syntax: "<salt>[;drop=w1,w2][;alias=from:to,from:to]"
        salt, *opts = spec.name.split(";")
        drop: frozenset[str] = frozenset()
        alias: dict[str, str] = {}
        for o in opts:
            key, _, val = o.partition("=")
            if key == "drop":
                drop = frozenset(w for w in val.split(",") if w)
            elif key == "alias":
                alias = dict(pair.split(":", 1) for pair in val.split(",") if ":" in pair)
        return HashEmbedder(salt=salt, drop=drop, alias=alias)
    if spec.kind == "st":
        return SentenceTransformerEmbedder(spec)
    if spec.kind == "openai":
        return OpenAIEmbedder(spec)
    if spec.kind == "clip":
        return OpenClipEmbedder(spec)
    raise ValueError(f"unknown model kind {spec.kind!r} (use st:, openai:, clip:, or hash)")


def _fingerprint(items: list[str]) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(it.encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def cached_embed(spec: ModelSpec, embedder: Embedder, items: list[str], is_query: bool, kind: str, cache: Path) -> np.ndarray:
    """kind: 'text' or 'image' (items are then file paths)."""
    key = hashlib.sha256(json.dumps(asdict(spec), sort_keys=True).encode()).hexdigest()[:12]
    path = cache / f"{key}-{'q' if is_query else 'd'}-{kind}-{_fingerprint(items)}.npy"
    if path.exists():
        return np.load(path)
    emb = embedder.embed_images(items) if kind == "image" else embedder.embed_texts(items, is_query)
    np.save(path, emb)
    return emb
