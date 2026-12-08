"""The interest profile: seed papers from config.yaml, fetched once and stored."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.parquet as pq

from radar.config import Config
from radar.models import Paper
from radar.store import PAPER_SCHEMA, Store, paper_row, write_table_atomic

# Bump when the scoring method changes, to force a rescore. 2: per-seed standardized scores.
SCORING_VERSION = 2


class IdFetcher(Protocol):
    def fetch_ids(self, ids: list[str]) -> list[Paper]: ...


def _seeds_path(store: Store):
    return store.root / "seeds" / "seeds.parquet"


def read_seed_papers(store: Store) -> dict[str, dict[str, Any]]:
    path = _seeds_path(store)
    if not path.exists():
        return {}
    return {row["id"]: row for row in pq.read_table(path).to_pylist()}


def ensure_seed_papers(
    store: Store, cfg: Config, client: IdFetcher, now: datetime
) -> tuple[list[dict[str, Any]], int]:
    """Seed paper records in config order, fetching any not stored yet.

    The stored file always matches the config exactly: removed seeds are dropped.
    Returns (records, number fetched from arXiv).
    """
    stored = read_seed_papers(store)
    wanted = [s.id for s in cfg.seed_papers]
    missing = [i for i in wanted if i not in stored]
    if missing:
        for p in client.fetch_ids(missing):
            stored[p.id] = paper_row(p, first_seen=now, now=now)
    if missing or set(stored) != set(wanted):
        rows = [stored[i] for i in wanted]
        write_table_atomic(pa.Table.from_pylist(rows, schema=PAPER_SCHEMA), _seeds_path(store))
    return [stored[i] for i in wanted], len(missing)


def profile_hash(model_name: str, seeds: list[dict[str, Any]]) -> str:
    """Identifies what a score was computed against; any change triggers a rescore."""
    payload = {
        "model": model_name,
        "seeds": sorted((s["id"], s["version"]) for s in seeds),
        "scoring": SCORING_VERSION,
    }
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:12]
