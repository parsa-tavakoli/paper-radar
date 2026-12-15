"""ISO-week helpers for the benchmark's week range and its tune/test split."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from radar.config import EvalConfig


def week_start(key: str) -> datetime:
    """Monday 00:00 UTC of an ISO week key like '2026-W38'."""
    year, week = key.split("-W")
    return datetime.combine(date.fromisocalendar(int(year), int(week), 1), datetime.min.time(), UTC)


def week_bounds(key: str) -> tuple[datetime, datetime]:
    start = week_start(key)
    return start, start + timedelta(days=7)


def week_key(dt: datetime) -> str:
    year, week, _ = dt.astimezone(UTC).isocalendar()
    return f"{year}-W{week:02d}"


def eval_weeks(cfg: EvalConfig) -> list[str]:
    start = week_start(cfg.first_week)
    return [week_key(start + timedelta(weeks=i)) for i in range(cfg.n_weeks)]


def split_weeks(cfg: EvalConfig) -> tuple[list[str], list[str]]:
    """(tuning weeks, held-out test weeks): the test set is the most recent weeks."""
    weeks = eval_weeks(cfg)
    return weeks[: -cfg.test_weeks], weeks[-cfg.test_weeks :]
