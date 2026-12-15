"""Load the benchmark weeks from the arXiv API into a separate store.

Each week is fetched once and recorded in state/backfill.json; later runs skip it, so the
benchmark corpus stays frozen even if papers get new versions on arXiv.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from radar.config import Config
from radar.evaluation.weeks import eval_weeks, week_bounds
from radar.ingest import WindowFetcher
from radar.store import Store

log = logging.getLogger(__name__)


@dataclass
class BackfillReport:
    fetched_weeks: list[str] = field(default_factory=list)
    skipped_weeks: list[str] = field(default_factory=list)
    papers: dict[str, int] = field(default_factory=dict)  # week -> papers stored in it

    def summary(self) -> str:
        total = sum(self.papers.values())
        return (
            f"Backfill: {len(self.fetched_weeks)} week(s) fetched, "
            f"{len(self.skipped_weeks)} already done; {total} papers in the benchmark weeks"
        )


def _state_path(store: Store):
    return store.state_dir / "backfill.json"


def read_backfill_state(store: Store) -> dict[str, Any]:
    path = _state_path(store)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run_backfill(
    cfg: Config,
    store: Store,
    client: WindowFetcher,
    *,
    now: datetime | None = None,
    force: bool = False,
) -> BackfillReport:
    now = (now or datetime.now(UTC)).astimezone(UTC)
    state = read_backfill_state(store)
    report = BackfillReport()
    for week in eval_weeks(cfg.eval):
        if week in state and not force:
            report.skipped_weeks.append(week)
        else:
            start, end = week_bounds(week)
            log.info("backfilling %s (%s to %s)", week, start.date(), end.date())
            result = client.fetch_window(cfg.categories, start, end)
            store.upsert(result.papers, now=now)
            state[week] = {
                "fetched": len(result.papers),
                "skipped": result.skipped,
                "pages": result.pages,
                "at": now.isoformat(),
            }
            # Saved after every week, so an interrupted backfill resumes where it stopped.
            store.state_dir.mkdir(parents=True, exist_ok=True)
            _state_path(store).write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
            report.fetched_weeks.append(week)
        report.papers[week] = len(store.read_partition(week))
    return report
