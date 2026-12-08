"""Weekly scoring: seeds → embeddings (cached) → scores for every stored paper."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import numpy as np

from radar.config import Config
from radar.embed import Embedder, EmbeddingCache, embed_with_cache
from radar.profile import IdFetcher, ensure_seed_papers, profile_hash
from radar.rank import Calibration, ScoreStore
from radar.store import Store

log = logging.getLogger(__name__)

_PAPER_COLUMNS = ["id", "version", "title", "abstract"]


@dataclass(frozen=True)
class ScoreReport:
    model: str
    profile: str
    seeds: int
    seeds_fetched: int
    embedded: int
    papers: int
    partitions_rescored: int
    duration_seconds: float

    def summary(self) -> str:
        weeks = "week" if self.partitions_rescored == 1 else "weeks"
        return (
            f"Score: {self.embedded} embedded, {self.papers} papers scored "
            f"({self.partitions_rescored} {weeks} rewritten), profile {self.profile}"
        )


def _rows(table) -> list[tuple[str, int, str, str]]:
    d = table.to_pydict()
    return list(zip(d["id"], d["version"], d["title"], d["abstract"], strict=True))


def run_score(
    cfg: Config,
    store: Store,
    embedder: Embedder,
    client: IdFetcher,
    *,
    now: datetime | None = None,
) -> ScoreReport:
    """Embed new papers and (re)score every partition whose scores are out of date.

    Scores are rewritten only when a partition gained papers or the profile changed
    (different model, seeds or scoring method), so an unchanged week leaves its files alone.
    A new profile is calibrated once on all papers stored at that time (see rank.py).
    """
    t0 = time.monotonic()
    now = (now or datetime.now(UTC)).astimezone(UTC)
    cache = EmbeddingCache(store.root, embedder.name)
    scores = ScoreStore(store.root)

    seeds, fetched = ensure_seed_papers(store, cfg, client, now)
    seed_rows = [(s["id"], s["version"], s["title"], s["abstract"]) for s in seeds]
    seed_vectors, embedded = embed_with_cache(cache, "seeds", embedder, seed_rows)
    seed_ids = [s["id"] for s in seeds]
    profile = profile_hash(embedder.name, seeds)
    log.info("profile %s: %d seeds (%d fetched)", profile, len(seeds), fetched)

    # Pass 1: make sure every paper has an embedding.
    partitions: dict[str, tuple[list[str], np.ndarray, int]] = {}
    for key in store.partition_keys():
        rows = _rows(store.read_partition_table(key, columns=_PAPER_COLUMNS))
        vectors, n_new = embed_with_cache(cache, key, embedder, rows)
        embedded += n_new
        partitions[key] = ([r[0] for r in rows], vectors, n_new)

    calibration_path = store.root / "seeds" / "calibration.json"
    calibration = Calibration.load(calibration_path)
    if calibration is None or calibration.profile != profile:
        all_vectors = np.concatenate([v for _, v, _ in partitions.values()] or [seed_vectors])
        calibration = Calibration.fit(profile, all_vectors, seed_vectors)
        calibration.save(calibration_path)
        log.info("calibrated profile %s on %d papers", profile, len(all_vectors))

    # Pass 2: rescore partitions that gained papers or were scored under another profile.
    papers = rescored = 0
    for key, (ids, vectors, n_new) in partitions.items():
        papers += len(ids)
        if n_new or not scores.is_current(key, ids, profile):
            scores.write(key, ids, vectors, seed_vectors, seed_ids, calibration)
            rescored += 1

    report = ScoreReport(
        model=embedder.name,
        profile=profile,
        seeds=len(seeds),
        seeds_fetched=fetched,
        embedded=embedded,
        papers=papers,
        partitions_rescored=rescored,
        duration_seconds=round(time.monotonic() - t0, 1),
    )
    store.append_run({"step": "score", "run_at": now, **asdict(report)})
    log.info(report.summary())
    return report
