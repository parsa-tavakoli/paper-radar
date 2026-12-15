"""Paper Radar dashboard. Run from the repo root:

uv run streamlit run dashboard/app.py
"""

import streamlit as st

from radar.dashboard_data import ARXIV_ACKNOWLEDGEMENT

st.set_page_config(page_title="Paper Radar", page_icon="📡", layout="wide")

pages = [
    st.Page("views/this_week.py", title="This week", icon="📡", default=True),
    st.Page("views/archive.py", title="Archive", icon="🗂️"),
    st.Page("views/metrics.py", title="Model & metrics", icon="📊"),
    st.Page("views/label.py", title="Label", icon="🏷️"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.caption(
        "Weekly recommender for new arXiv papers in cs.CV, cs.LG and cs.AI, "
        "ranked by similarity to a set of seed papers."
    )
    st.caption(
        f"{ARXIV_ACKNOWLEDGEMENT} Paper Radar is an independent project, not reviewed or "
        "approved by arXiv. Titles and abstracts link to [arxiv.org](https://arxiv.org)."
    )

nav.run()
