import streamlit as st
from common import paper_card, require_papers

from radar.config import load_config
from radar.dashboard_data import config_path, filter_papers, weeks

st.title("This week")
df = require_papers()

try:
    default_n = load_config(config_path()).ranking.list_size
except Exception:
    default_n = 20

all_weeks = weeks(df)
left, mid, right = st.columns([1, 2, 1])
week = left.selectbox("Week", all_weeks, index=0, help="ISO week the radar first stored the paper")
week_df = filter_papers(df, weeks=[week])
cats = sorted(week_df["primary_category"].unique())
chosen = mid.multiselect("Primary category", cats, placeholder="All categories")
n = right.number_input("Papers to show", min_value=5, max_value=500, value=default_n, step=5)

shown = filter_papers(week_df, categories=chosen)
st.caption(
    f"{len(shown):,} of {len(week_df):,} papers first seen in {week}, "
    "ranked by how unusually close each one is to its nearest seed paper."
)
for rank, row in enumerate(shown.head(int(n)).itertuples(index=False), 1):
    paper_card(row, rank)
