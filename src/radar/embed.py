"""Text embeddings: a model interface and an on-disk cache on the data branch.

Every model sits behind the same small `Embedder` interface, so the Phase 3 benchmark can
swap models with a config change. Vectors are L2-normalized, so a dot product is the
cosine similarity.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from radar.store import write_table_atomic

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str  # filesystem-safe cache key, unique per model
    dim: int

    def paper_text(self, title: str, abstract: str) -> str: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim) with unit-length rows."""
        ...


def cache_name(model_id: str) -> str:
    return model_id.replace("/", "__")


class SentenceTransformerEmbedder:
    """Any sentence-transformers model, e.g. BAAI/bge-small-en-v1.5."""

    def __init__(self, model_id: str, batch_size: int = 64, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, only when used

        self.model_id = model_id
        self.name = cache_name(model_id)
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_id, device=device)
        tokenizer = getattr(self._model, "tokenizer", None)
        sep = getattr(tokenizer, "sep_token", None)
        # Title and abstract joined by the tokenizer's separator token, as SPECTER does.
        self._sep = f" {sep} " if sep else ". "
        self.dim = int(self.encode(["dimension probe"]).shape[1])

    def paper_text(self, title: str, abstract: str) -> str:
        return f"{title}{self._sep}{abstract}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


_CACHE_SCHEMA = pa.schema([("id", pa.string()), ("version", pa.int32()), ("vector", pa.binary())])

CacheEntries = dict[str, tuple[int, np.ndarray]]  # id -> (version, vector)


class EmbeddingCache:
    """Vectors stored as float16 bytes, one file per partition key, per model.

    Layout: embeddings/<model>/<key>.parquet. float16 halves the size with no effect on
    ranking (cosine similarities change in the fourth decimal at most).
    """

    def __init__(self, root: Path | str, model_name: str) -> None:
        self.dir = Path(root) / "embeddings" / model_name

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.parquet"

    def read(self, key: str) -> CacheEntries:
        path = self._path(key)
        if not path.exists():
            return {}
        table = pq.read_table(path).to_pydict()
        return {
            pid: (version, np.frombuffer(blob, dtype=np.float16).astype(np.float32))
            for pid, version, blob in zip(
                table["id"], table["version"], table["vector"], strict=True
            )
        }

    def write(self, key: str, entries: CacheEntries) -> None:
        ids = sorted(entries)
        table = pa.Table.from_pydict(
            {
                "id": ids,
                "version": [entries[i][0] for i in ids],
                "vector": [entries[i][1].astype(np.float16).tobytes() for i in ids],
            },
            schema=_CACHE_SCHEMA,
        )
        write_table_atomic(table, self._path(key))


def embed_with_cache(
    cache: EmbeddingCache,
    key: str,
    embedder: Embedder,
    rows: Sequence[tuple[str, int, str, str]],
) -> tuple[np.ndarray, int]:
    """Vectors for `rows` of (id, version, title, abstract), in the same order.

    Only papers missing from the cache, or cached at an older version, are embedded. The
    cache file is rewritten only if something changed, and keeps exactly these papers.
    Returns (matrix of shape (len(rows), dim), number of papers newly embedded).
    """
    cached = cache.read(key)
    todo = [r for r in rows if cached.get(r[0], (None,))[0] != r[1]]
    if todo:
        log.info("embedding %d paper(s) for %s", len(todo), key)
        vectors = embedder.encode([embedder.paper_text(r[2], r[3]) for r in todo])
        for r, vec in zip(todo, vectors, strict=True):
            cached[r[0]] = (r[1], vec)
    wanted = {r[0] for r in rows}
    if todo or set(cached) != wanted:
        cache.write(key, {i: cached[i] for i in wanted})
    if not rows:
        return np.zeros((0, embedder.dim), dtype=np.float32), len(todo)
    matrix = np.stack([cached[r[0]][1] for r in rows]).astype(np.float32)
    return matrix, len(todo)
