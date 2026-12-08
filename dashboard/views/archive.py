import streamlit as st
from common import paper_card, require_papers

from radar.dashboard_data import filter_papers, weeks

st.title("Archive")
df = require_papers()

c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
text = c1.text_input("Search titles and abstracts", placeholder="e.g. segmentation")
chosen_weeks = c2.multiselect("Weeks", weeks(df), placeholder="All weeks")
chosen_cats = c3.multiselect(
    "Primary category", sorted(df["primary_category"].unique()), placeholder="All categories"
)
sort = c4.selectbox("Sort by", ["Score", "Newest"])

result = filter_papers(df, weeks=chosen_weeks, categories=chosen_cats, text=text)
if sort == "Newest":
    result = result.sort_values("published", ascending=False)

st.caption(f"{len(result):,} of {len(df):,} papers. Select a row to read its abstract.")
event = st.dataframe(
    result[["title", "seed_label", "score", "primary_category", "published", "url"]],
    column_config={
        "title": st.column_config.TextColumn("Title", width="large"),
        "seed_label": st.column_config.TextColumn("Closest seed"),
        "score": st.column_config.NumberColumn("Score", format="%.1f"),
        "primary_category": st.column_config.TextColumn("Category"),
        "published": st.column_config.DatetimeColumn("Published", format="D MMM YYYY"),
        "url": st.column_config.LinkColumn("arXiv", display_text="open"),
    },
    hide_index=True,
    width="stretch",
    height=520,
    on_select="rerun",
    selection_mode="single-row",
)
selected = event.selection.rows if event and event.selection else []
if selected:
    paper_card(next(result.iloc[selected[0] : selected[0] + 1].itertuples(index=False)))
