"""Data access for the Streamlit dashboard.

Kept free of Streamlit so it can be tested directly. Paths default to `data/` and
`config.yaml` in the working directory (run the dashboard from the repo root) and can be
overridden with RADAR_DATA_DIR and RADAR_CONFIG.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import yaml

from radar.store import Store

ARXIV_ACKNOWLEDGEMENT = "Thank you to arXiv for use of its open access interoperability."


def data_dir() -> Path:
    return Path(os.environ.get("RADAR_DATA_DIR", "data"))


def config_path() -> Path:
    return Path(os.environ.get("RADAR_CONFIG", "config.yaml"))


def eval_dir() -> Path:
    """Pool, labels and benchmark results (Phase 3)."""
    return Path(os.environ.get("RADAR_EVAL_DIR", "eval"))


def seed_labels(store: Store, config: Path) -> dict[str, str]:
    """Display name per seed ID: the note from config.yaml, else the stored title."""
    labels: dict[str, str] = {}
    con = store.connect()
    if _has_view(con, "seeds"):
        labels.update(dict(con.execute("SELECT id, title FROM seeds").fetchall()))
    if config.exists():
        raw = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
        for seed in raw.get("seed_papers", []):
            if seed.get("note"):
                labels[str(seed["id"])] = seed["note"]
    return labels


def _has_view(con, name: str) -> bool:
    return bool(
        con.execute(
            "SELECT count(*) FROM duckdb_views() WHERE view_name = ? AND NOT internal", [name]
        ).fetchone()[0]
    )


def load_papers(data: Path | None = None, config: Path | None = None) -> pd.DataFrame:
    """All stored papers with their scores, one row per paper, best score first.

    Columns: id, title, abstract, authors, primary_category, categories, published,
    first_seen, week (ISO week the radar first stored it), score, similarity,
    nearest_seed, seed_label, url. Score columns are empty before `radar score` has run.
    """
    store = Store(data or data_dir())
    con = store.connect()
    score_cols = (
        "s.score, s.similarity, s.nearest_seed"
        if _has_view(con, "scores")
        else "NULL::FLOAT AS score, NULL::FLOAT AS similarity, NULL::VARCHAR AS nearest_seed"
    )
    join = "LEFT JOIN scores s USING (id)" if _has_view(con, "scores") else ""
    df = con.execute(
        f"""
        SELECT p.id, p.title, p.abstract, p.authors, p.primary_category, p.categories,
               p.published, p.first_seen, strftime(p.first_seen, '%G-W%V') AS week,
               {score_cols}
        FROM papers p {join}
        ORDER BY score DESC NULLS LAST, p.published DESC
        """
    ).df()
    labels = seed_labels(store, config or config_path())
    df["seed_label"] = df["nearest_seed"].map(labels)
    df["url"] = "https://arxiv.org/abs/" + df["id"]
    return df


def weeks(df: pd.DataFrame) -> list[str]:
    """ISO weeks in which papers were first stored, newest first."""
    return sorted(df["week"].dropna().unique(), reverse=True)


def filter_papers(
    df: pd.DataFrame,
    *,
    weeks: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    min_score: float | None = None,
    text: str | None = None,
) -> pd.DataFrame:
    """Rows matching every given filter; text matches title or abstract, case-insensitive."""
    mask = pd.Series(True, index=df.index)
    if weeks:
        mask &= df["week"].isin(weeks)
    if categories:
        mask &= df["primary_category"].isin(categories)
    if min_score is not None:
        mask &= df["score"].fillna(float("-inf")) >= min_score
    if text and text.strip():
        needle = text.strip()
        mask &= df["title"].str.contains(needle, case=False, regex=False) | df[
            "abstract"
        ].str.contains(needle, case=False, regex=False)
    return df[mask]


def format_authors(authors: Sequence[str] | None, limit: int = 4) -> str:
    authors = list(authors if authors is not None else [])
    if len(authors) <= limit:
        return ", ".join(authors)
    return ", ".join(authors[:limit]) + f" et al. ({len(authors)} authors)"
