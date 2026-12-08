"""Shared helpers for the dashboard pages."""

import streamlit as st

from radar.dashboard_data import data_dir, format_authors, load_papers


@st.cache_data(ttl=600, show_spinner="Loading papers…")
def papers():
    return load_papers()


def require_papers():
    """Load the papers, or explain how to get the data and stop the page."""
    try:
        df = papers()
    except Exception as e:  # missing or unreadable data directory
        df = None
        error = e
    if df is None or df.empty:
        st.info(
            f"No papers found in `{data_dir()}`. Check out the data branch first:\n\n"
            "```\ngit fetch origin data && git worktree add data origin/data\n```"
        )
        if df is None:
            st.caption(f"Details: {error}")
        st.stop()
    if df["score"].isna().all():
        st.warning("Papers are not scored yet: run `uv run radar score --data-dir data`.")
    return df


def paper_card(row, rank: int | None = None) -> None:
    with st.container(border=True):
        prefix = f"{rank}. " if rank is not None else ""
        st.markdown(f"**{prefix}[{row.title}]({row.url})**")
        st.caption(
            f"{format_authors(row.authors)} · {row.primary_category} · "
            f"published {row.published:%d %b %Y}"
        )
        if row.seed_label is not None and row.score == row.score:  # score is not NaN
            st.markdown(
                f"Closest to **{row.seed_label}** · score {row.score:.1f} · "
                f"similarity {row.similarity:.2f}"
            )
        with st.expander("Abstract"):
            st.write(row.abstract)
