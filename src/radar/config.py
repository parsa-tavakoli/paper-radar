"""Typed loading and validation of config.yaml."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from radar.models import ARXIV_ID_RE

DEFAULT_CONFIG_PATH = Path("config.yaml")

CATEGORY_RE = re.compile(r"^[a-z\-]+(\.[A-Za-z\-]+)?$")
ISO_WEEK_RE = re.compile(r"^\d{4}-W(0[1-9]|[1-4]\d|5[0-3])$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SeedPaper(_Strict):
    id: str
    note: str = ""

    @field_validator("id")
    @classmethod
    def _valid_id(cls, v: str) -> str:
        v = v.strip()
        if not ARXIV_ID_RE.match(v):
            raise ValueError(f"not an arXiv ID without version: {v!r}")
        return v


class RankingConfig(_Strict):
    list_size: int = Field(20, ge=1, le=500)  # papers shown by default on "This week"


class EmbeddingConfig(_Strict):
    # Hugging Face model id. bge-small reads up to 512 tokens (MiniLM stops at 256, shorter
    # than many abstracts) and runs comfortably on CPU.
    model: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = Field(64, ge=1, le=1024)


class IngestConfig(_Strict):
    request_delay_seconds: float = Field(3.0, ge=3.0)  # arXiv asks for at least 3 s
    page_size: int = Field(200, ge=1, le=2000)
    max_retries: int = Field(5, ge=0, le=20)
    retry_backoff_seconds: float = Field(5.0, ge=0)
    # HTTP 429 means arXiv is throttling; bursts can last minutes, so back off harder.
    rate_limit_backoff_seconds: float = Field(60.0, ge=0)
    max_backoff_seconds: float = Field(600.0, gt=0)
    # First run with no watermark: how far back to fetch.
    initial_lookback_days: int = Field(7, ge=1, le=365)
    # Re-fetch this far before the watermark. A paper's timestamp is its submission time,
    # but it only appears in the API once announced, which can be days later (weekends,
    # holidays). Re-fetching is harmless because upserts are idempotent.
    overlap_days: int = Field(7, ge=0, le=30)
    # Long gaps are fetched in windows of this size; arXiv is slow on huge result sets.
    chunk_days: int = Field(7, ge=1, le=31)


class EvalConfig(_Strict):
    """The offline benchmark (Phase 3). Changing these after labeling starts changes the pool."""

    # Consecutive ISO weeks of v1 publication, backfilled into a separate, frozen store.
    first_week: str = "2026-W38"
    n_weeks: int = Field(10, ge=2, le=52)
    # The last `test_weeks` weeks are held out: methods are chosen on the earlier weeks
    # and scored on these once, at the end.
    test_weeks: int = Field(4, ge=1)
    pool_depth: int = Field(20, ge=10, le=100)  # each ranker's top-k goes into the pool
    random_per_week: int = Field(15, ge=0, le=200)  # plus a random sample, for the base rate
    seed: int = 13

    @field_validator("first_week")
    @classmethod
    def _valid_week(cls, v: str) -> str:
        if not ISO_WEEK_RE.match(v):
            raise ValueError(f"not an ISO week like 2026-W38: {v!r}")
        return v

    @model_validator(mode="after")
    def _split(self) -> EvalConfig:
        if self.test_weeks >= self.n_weeks:
            raise ValueError("test_weeks must be smaller than n_weeks")
        return self


class Config(_Strict):
    categories: list[str] = Field(min_length=1)
    seed_papers: list[SeedPaper] = Field(min_length=1)
    keywords: list[str] = Field(default_factory=list)
    ranking: RankingConfig = RankingConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    ingest: IngestConfig = IngestConfig()
    eval: EvalConfig = EvalConfig()

    @field_validator("categories")
    @classmethod
    def _valid_categories(cls, v: list[str]) -> list[str]:
        bad = [c for c in v if not CATEGORY_RE.match(c)]
        if bad:
            raise ValueError(f"invalid arXiv categories: {bad}")
        if len(set(v)) != len(v):
            raise ValueError("duplicate categories")
        return v

    @field_validator("seed_papers")
    @classmethod
    def _unique_seeds(cls, v: list[SeedPaper]) -> list[SeedPaper]:
        ids = [s.id for s in v]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate seed paper IDs")
        return v

    @field_validator("keywords")
    @classmethod
    def _clean_keywords(cls, v: list[str]) -> list[str]:
        cleaned = [k.strip() for k in v if k.strip()]
        if len({k.lower() for k in cleaned}) != len(cleaned):
            raise ValueError("duplicate keywords")
        return cleaned


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Read and validate a YAML config file."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config.model_validate(raw)
