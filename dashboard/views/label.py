import streamlit as st

from radar.config import load_config
from radar.dashboard_data import config_path, eval_dir
from radar.evaluation.pool import LABELING_GUIDE, append_label, read_labels, read_pool
from radar.evaluation.weeks import split_weeks


@st.cache_data(show_spinner=False)
def pool_rows(path: str, mtime: float):  # mtime: reload when the pool file changes
    return sorted(read_pool(path), key=lambda r: r["position"])


st.title("Label")
directory = eval_dir()
pool_file = directory / "pool.parquet"
if not pool_file.exists():
    st.info("No labeling pool yet. Build it with `uv run radar eval pool`.")
    st.stop()

pool = pool_rows(str(directory), pool_file.stat().st_mtime)
by_id = {r["id"]: r for r in pool}
labels = read_labels(directory)
try:
    _, test_weeks = split_weeks(load_config(config_path()).eval)
except Exception:
    test_weeks = []

state = st.session_state
state.setdefault("history", [])  # papers rated in this session, for "Back"
state.setdefault("review", None)  # an earlier paper being re-rated


def rate(paper_id: str, label: int) -> None:
    append_label(directory, paper_id, label)
    state.history.append(paper_id)
    state.review = None


def back() -> None:
    if state.history:
        state.review = state.history.pop()


with st.expander("How to rate", expanded=not labels):
    st.markdown(LABELING_GUIDE)

if state.review in by_id:
    current = by_id[state.review]
else:
    current = next((r for r in pool if r["id"] not in labels), None)

done = sum(r["id"] in labels for r in pool)
st.progress(done / len(pool), text=f"{done} of {len(pool)} papers rated")
if current is None:
    st.success("Every paper in the pool is rated. Run `uv run radar eval benchmark`.")
    st.stop()

week = current["week"]
week_rows = [r for r in pool if r["week"] == week]
week_done = sum(r["id"] in labels for r in week_rows)
split = "test week" if week in test_weeks else "tuning week"
st.caption(f"{week} ({split}) · {week_done} of {len(week_rows)} rated in this week")

with st.container(border=True):
    url = f"https://arxiv.org/abs/{current['id']}"
    st.markdown(f"### [{current['title']}]({url})")
    authors = current["authors"] or []
    shown = ", ".join(authors[:6]) + (
        f" et al. ({len(authors)} authors)" if len(authors) > 6 else ""
    )
    st.caption(f"{shown} · {current['primary_category']}")
    st.write(current["abstract"])

if state.review:
    st.info(f"Re-rating an earlier paper (currently rated {labels.get(current['id'])}).")

c0, c1, c2, cb = st.columns(4)
pid = current["id"]
c0.button("0 · No", shortcut="0", on_click=rate, args=(pid, 0), width="stretch")
c1.button("1 · Somewhat", shortcut="1", on_click=rate, args=(pid, 1), width="stretch")
c2.button("2 · Very", shortcut="2", on_click=rate, args=(pid, 2), width="stretch")
cb.button("← Back", shortcut="B", on_click=back, disabled=not state.history, width="stretch")
st.caption("Ratings are saved to `eval/labels.csv` as you go; you can stop and resume anytime.")
