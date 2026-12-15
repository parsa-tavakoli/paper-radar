import json

import pandas as pd
import streamlit as st

from radar.dashboard_data import eval_dir
from radar.evaluation.pool import RESULTS_FILE, progress, read_labels, read_pool

st.title("Model & metrics")
st.markdown(
    "How well does each ranking method put the papers worth reading at the top? Every "
    "method ranks the same past weeks; papers were rated by hand without knowing which "
    "method suggested them (0 = not relevant, 1 = somewhat, 2 = very relevant)."
)

directory = eval_dir()
pool = read_pool(directory)
labels = read_labels(directory)
if pool:
    weeks = progress(pool, labels)
    full = sum(d == t for d, t in weeks.values())
    rated = sum(r["id"] in labels for r in pool)
    st.caption(
        f"Labeling: {rated} of {len(pool)} pool papers rated; "
        f"{full} of {len(weeks)} weeks complete."
    )

path = directory / RESULTS_FILE
if not path.exists():
    st.info(
        "No results yet. Rate papers on the Label page, then run `uv run radar eval benchmark`."
    )
    st.stop()
results = json.loads(path.read_text(encoding="utf-8"))
descriptions = {r["name"]: r["description"] for r in results["rankers"]}
production = results["production"]


def fmt(m: dict) -> str:
    if m["mean"] is None:
        return "–"
    return f"{m['mean']:.3f}  [{m['lo']:.2f}, {m['hi']:.2f}]"


def verdict(d: dict, name: str) -> str:
    if name == production:
        return "production"
    if d["mean"] is None:
        return "–"
    if d["lo"] > 0:
        return "better"
    if d["hi"] < 0:
        return "worse"
    return "no clear difference"


def table(summary: dict) -> pd.DataFrame:
    rows = []
    for name, m in summary.items():
        rows.append(
            {
                "Method": name,
                "Description": descriptions.get(name, ""),
                "nDCG@10 [95% CI]": fmt(m["ndcg@10"]),
                "P@10": m["p@10"]["mean"],
                "R@20": m["r@20"]["mean"],
                "Δ nDCG@10 vs production": fmt(m["delta_ndcg@10"]),
                "Verdict": verdict(m["delta_ndcg@10"], name),
                "_sort": m["ndcg@10"]["mean"] or 0,
            }
        )
    return pd.DataFrame(rows).sort_values("_sort", ascending=False).drop(columns="_sort")


def show_split(split: str, title: str) -> None:
    summary = (results.get("summary") or {}).get(split)
    weeks = results["labeled_weeks"][split]
    st.subheader(title)
    if not summary:
        st.info(f"No fully rated {'test' if split == 'test' else 'tuning'} weeks yet.")
        return
    st.caption(f"{len(weeks)} week(s): {', '.join(weeks)}. Intervals: bootstrap over weeks.")
    st.dataframe(
        table(summary),
        hide_index=True,
        width="stretch",
        column_config={
            "P@10": st.column_config.NumberColumn(format="%.2f"),
            "R@20": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    base = results["base_rate"].get(split) or {}
    if base.get("n"):
        st.caption(
            f"For scale: in a random sample of {base['n']} papers from the same weeks, "
            f"{base['relevant']:.0%} were relevant and {base['very_relevant']:.0%} very relevant."
        )


show_split("tune", "Tuning weeks: comparing methods")

per_week = pd.DataFrame(results["per_week"])
if not per_week.empty:
    st.subheader("nDCG@10 per week")
    chart = per_week[per_week["week"].isin(results["labeled_weeks"]["tune"])]
    st.line_chart(chart.pivot(index="week", columns="ranker", values="ndcg@10"))

if results.get("test_revealed"):
    show_split("test", "Held-out test weeks (scored once)")
else:
    st.subheader("Held-out test weeks")
    st.caption(
        f"{', '.join(results['weeks']['test'])} stay hidden while methods are compared, so the "
        "choice can't be tuned to them. They are scored once, with `radar eval benchmark --final`."
    )

with st.expander("What the metrics mean"):
    st.markdown(
        "- **nDCG@10**: quality of the top 10, rewarding very relevant papers near the top. "
        "1.0 is the best possible top 10 given the ratings.\n"
        "- **P@10**: share of the top 10 rated relevant (1 or 2).\n"
        "- **R@20**: share of the week's known relevant papers found in the top 20.\n"
        "- **Δ vs production**: paired difference to the method the weekly pipeline uses. "
        "If its interval excludes 0 the difference is unlikely to be noise."
    )
