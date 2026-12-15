"""The ranking methods the benchmark compares.

Every ranker scores all papers of one week (higher is better):

- bm25: classic keyword search with the config keywords as the query. No ML; the floor
  every learned method has to beat.
- <model>:max, :max-z, :centroid: embedding similarity to the seed papers. `max` is the
  raw similarity to the closest seed, `max-z` the per-seed standardized version used in
  production (see radar.rank), `centroid` the similarity to the mean of the seeds.
- rrf: reciprocal rank fusion of keyword search and two embedding rankers, a standard
  way to combine rankers without tuning weights.

Three embedding models: all-MiniLM-L6-v2 (small, general), bge-small (production, general)
and SPECTER (trained on scientific papers and their citations).
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from radar.embed import Embedder, EmbeddingCache, embed_with_cache
from radar.rank import Calibration, score_vectors
from radar.store import Store

log = logging.getLogger(__name__)

EMBEDDING_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
    "specter": "sentence-transformers/allenai-specter",
}


@dataclass(frozen=True)
class RankerSpec:
    name: str
    description: str
    kind: str  # "bm25" | "embed" | "rrf"
    model: str | None = None  # key of EMBEDDING_MODELS
    method: str | None = None  # "max" | "max-z" | "centroid"
    parts: tuple[str, ...] = ()  # rrf inputs


PRODUCTION = "bge-small:max-z"

RANKERS: tuple[RankerSpec, ...] = (
    RankerSpec("bm25", "Keyword search (BM25) on the config keywords, no ML", "bm25"),
    RankerSpec(
        "bge-small:centroid",
        "bge-small, similarity to the mean of the seeds",
        "embed",
        "bge-small",
        "centroid",
    ),
    RankerSpec(
        "bge-small:max",
        "bge-small, raw similarity to the closest seed",
        "embed",
        "bge-small",
        "max",
    ),
    RankerSpec(
        "bge-small:max-z",
        "bge-small, standardized similarity to the closest seed (production)",
        "embed",
        "bge-small",
        "max-z",
    ),
    RankerSpec(
        "minilm:max-z",
        "MiniLM (smaller general model), standardized closest seed",
        "embed",
        "minilm",
        "max-z",
    ),
    RankerSpec(
        "specter:max-z",
        "SPECTER (scientific-paper model), standardized closest seed",
        "embed",
        "specter",
        "max-z",
    ),
    RankerSpec(
        "rrf",
        "Fusion of BM25, bge-small and SPECTER (reciprocal rank fusion)",
        "rrf",
        parts=("bm25", "bge-small:max-z", "specter:max-z"),
    ),
)

RANKER_NAMES = tuple(r.name for r in RANKERS)


def models_needed(rankers: Sequence[RankerSpec] = RANKERS) -> list[str]:
    return sorted({r.model for r in rankers if r.model})


# ---- corpus ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class WeekCorpus:
    week: str
    ids: list[str]
    versions: list[int]
    titles: list[str]
    abstracts: list[str]
    authors: list[list[str]]
    categories: list[str]  # primary category

    def __len__(self) -> int:
        return len(self.ids)

    def rows(self) -> list[tuple[str, int, str, str]]:
        return list(zip(self.ids, self.versions, self.titles, self.abstracts, strict=True))


def load_corpus(store: Store, weeks: Sequence[str]) -> dict[str, WeekCorpus]:
    """The stored papers of each week, sorted by ID. Every week must be backfilled."""
    missing = [w for w in weeks if w not in set(store.partition_keys())]
    if missing:
        raise ValueError(f"weeks not backfilled yet: {', '.join(missing)}")
    corpus = {}
    for week in weeks:
        cols = ["id", "version", "title", "abstract", "authors", "primary_category"]
        t = store.read_partition_table(week, columns=cols).sort_by("id").to_pydict()
        corpus[week] = WeekCorpus(
            week,
            t["id"],
            t["version"],
            t["title"],
            t["abstract"],
            t["authors"],
            t["primary_category"],
        )
    return corpus


# ---- BM25 -----------------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def bm25_scores(
    docs: Sequence[str], query: Sequence[str], k1: float = 1.5, b: float = 0.75
) -> np.ndarray:
    """Okapi BM25 of each document for a bag-of-words query."""
    tokenized = [tokenize(d) for d in docs]
    n = len(tokenized)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    terms = sorted(set(query))
    lengths = np.array([len(t) for t in tokenized], dtype=np.float64)
    avg_len = lengths.mean() or 1.0
    counts = [Counter(t) for t in tokenized]
    scores = np.zeros(n, dtype=np.float64)
    for term in terms:
        tf = np.array([c.get(term, 0) for c in counts], dtype=np.float64)
        df = int((tf > 0).sum())
        if df == 0:
            continue
        idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
        scores += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths / avg_len))
    return scores.astype(np.float32)


def keyword_query(keywords: Sequence[str]) -> list[str]:
    return sorted({tok for k in keywords for tok in tokenize(k)})


# ---- fusion and ordering --------------------------------------------------------------------


def rank_order(ids: Sequence[str], scores: np.ndarray) -> list[int]:
    """Indices from best to worst; ties broken by arXiv ID so rankings are deterministic."""
    return list(np.lexsort((np.asarray(ids), -np.asarray(scores, dtype=np.float64))))


def rrf_scores(ids: Sequence[str], parts: Sequence[np.ndarray], k: int = 60) -> np.ndarray:
    fused = np.zeros(len(ids), dtype=np.float64)
    for scores in parts:
        for rank, idx in enumerate(rank_order(ids, scores), start=1):
            fused[idx] += 1.0 / (k + rank)
    return fused.astype(np.float32)


# ---- scoring --------------------------------------------------------------------------------


class EvalScorer:
    """Scores every benchmark week with every ranker.

    Embeddings are cached per model under `cache_root/embeddings/`, so after the first run
    scoring takes seconds. Each model's calibration (for max-z) is fit on all benchmark
    papers: unsupervised statistics, no labels involved.
    """

    def __init__(
        self,
        corpus: Mapping[str, WeekCorpus],
        seeds: Sequence[dict[str, Any]],
        keywords: Sequence[str],
        embedders: Mapping[str, Embedder],
        cache_root: Path | str,
        rankers: Sequence[RankerSpec] = RANKERS,
    ) -> None:
        missing = [m for m in models_needed(rankers) if m not in embedders]
        if missing:
            raise ValueError(f"no embedder for: {', '.join(missing)}")
        self.corpus = corpus
        self.rankers = tuple(rankers)
        self.query = keyword_query(keywords)
        self._seed_rows = [(s["id"], s["version"], s["title"], s["abstract"]) for s in seeds]
        self._embedders = embedders
        self._cache_root = Path(cache_root)
        self._vectors: dict[tuple[str, str], np.ndarray] = {}
        self._seed_vectors: dict[str, np.ndarray] = {}
        self._calibration: dict[str, Calibration] = {}
        self._cache: dict[str, dict[str, np.ndarray]] = {}

    def _prepare(self, model: str) -> None:
        if model in self._seed_vectors:
            return
        embedder = self._embedders[model]
        cache = EmbeddingCache(self._cache_root, embedder.name)
        self._seed_vectors[model], _ = embed_with_cache(cache, "seeds", embedder, self._seed_rows)
        for week, c in self.corpus.items():
            self._vectors[(model, week)], _ = embed_with_cache(cache, week, embedder, c.rows())
        all_vectors = np.concatenate([self._vectors[(model, w)] for w in self.corpus])
        self._calibration[model] = Calibration.fit(model, all_vectors, self._seed_vectors[model])

    def scores(self, week: str) -> dict[str, np.ndarray]:
        if week in self._cache:
            return self._cache[week]
        c = self.corpus[week]
        out: dict[str, np.ndarray] = {}
        for spec in self.rankers:
            if spec.kind == "bm25":
                texts = [f"{t} {a}" for t, a in zip(c.titles, c.abstracts, strict=True)]
                out[spec.name] = bm25_scores(texts, self.query)
            elif spec.kind == "embed":
                self._prepare(spec.model)
                s = score_vectors(
                    self._vectors[(spec.model, week)],
                    self._seed_vectors[spec.model],
                    self._calibration[spec.model] if spec.method == "max-z" else None,
                )
                out[spec.name] = s.centroid if spec.method == "centroid" else s.score
            elif spec.kind == "rrf":
                out[spec.name] = rrf_scores(c.ids, [out[p] for p in spec.parts])
            else:  # pragma: no cover - guarded by the RANKERS definition
                raise ValueError(f"unknown ranker kind: {spec.kind}")
        self._cache[week] = out
        return out

    def rankings(self, week: str) -> dict[str, list[str]]:
        """Each ranker's full ranking of the week's papers, best first."""
        ids = self.corpus[week].ids
        return {name: [ids[i] for i in rank_order(ids, s)] for name, s in self.scores(week).items()}
