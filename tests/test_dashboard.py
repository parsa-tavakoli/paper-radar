from datetime import UTC, datetime
from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="needs the dashboard extra")

from conftest import FakeEmbedder, FakeIdFetcher  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402
from test_score import SEEDS, paper  # noqa: E402

from radar.config import Config  # noqa: E402
from radar.dashboard_data import filter_papers, format_authors, load_papers, weeks  # noqa: E402
from radar.score import run_score  # noqa: E402
from radar.store import Store  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUN1 = datetime(2026, 11, 23, 15, tzinfo=UTC)  # ISO week 2026-W48
RUN2 = datetime(2026, 11, 30, 15, tzinfo=UTC)  # ISO week 2026-W49
PUB = datetime(2026, 11, 20, tzinfo=UTC)


@pytest.fixture
def data(tmp_path, monkeypatch):
    store = Store(tmp_path / "data")
    store.upsert(
        [
            paper("2611.00001", PUB, "diffusion denoising video generation"),
            paper("2611.00002", PUB, "soil moisture farming sensors"),
        ],
        now=RUN1,
    )
    store.upsert([paper("2612.00003", PUB, "graph convolutional networks molecules")], now=RUN2)
    config = tmp_path / "config.yaml"
    config.write_text(
        "categories: [cs.LG]\nseed_papers:\n"
        + "".join(f'  - id: "{i}"\n    note: Seed {i}\n' for i in SEEDS)
        + "ranking:\n  list_size: 5\n"
    )
    cfg = Config.model_validate(
        {"categories": ["cs.LG"], "seed_papers": [{"id": i} for i in SEEDS]}
    )
    run_score(cfg, store, FakeEmbedder(), FakeIdFetcher(SEEDS), now=RUN2)
    monkeypatch.setenv("RADAR_DATA_DIR", str(store.root))
    monkeypatch.setenv("RADAR_CONFIG", str(config))
    import streamlit as st

    st.cache_data.clear()
    return store.root, config


def test_load_papers_joins_scores_and_labels(data):
    df = load_papers(*data)
    assert len(df) == 3
    assert list(df["score"]) == sorted(df["score"], reverse=True)
    row = df.set_index("id").loc["2612.00003"]
    assert row["week"] == "2026-W49"
    assert row["seed_label"] == "Seed 1609.02907"
    assert row["url"] == "https://arxiv.org/abs/2612.00003"
    assert weeks(df) == ["2026-W49", "2026-W48"]


def test_load_papers_before_scoring(tmp_path):
    store = Store(tmp_path)
    store.upsert([paper("2611.00001", PUB, "anything")], now=RUN1)
    df = load_papers(tmp_path, tmp_path / "missing.yaml")
    assert len(df) == 1 and df["score"].isna().all()


def test_filters(data):
    df = load_papers(*data)
    assert set(filter_papers(df, weeks=["2026-W48"])["id"]) == {"2611.00001", "2611.00002"}
    assert list(filter_papers(df, text="SOIL")["id"]) == ["2611.00002"]
    assert filter_papers(df, categories=["math.CO"]).empty
    cutoff = float(df["score"].median())
    assert len(filter_papers(df, min_score=cutoff)) == int((df["score"] >= cutoff).sum())
    assert len(filter_papers(df, min_score=float(df["score"].max()) + 1)) == 0


def test_format_authors():
    assert format_authors(["A", "B"]) == "A, B"
    assert format_authors(list("ABCDEF"), limit=2) == "A, B et al. (6 authors)"
    assert format_authors(None) == ""


def run_app(page: str | None = None) -> AppTest:
    at = AppTest.from_file(str(REPO / "dashboard" / "app.py"), default_timeout=30)
    at.run()
    if page:
        at.switch_page(page)
        at.run()
    assert not at.exception, at.exception
    return at


def test_this_week_page_shows_latest_week(data):
    at = run_app()
    assert at.title[0].value == "This week"
    assert at.selectbox[0].value == "2026-W49"
    text = " ".join(m.value for m in at.markdown)
    assert "Graph" in text or "graph" in text  # the only W49 paper
    assert "soil" not in text.lower()


def test_this_week_page_can_switch_week(data):
    at = run_app()
    at.selectbox[0].select("2026-W48").run()
    captions = " ".join(c.value for c in at.caption)
    assert "2 of 2 papers first seen in 2026-W48" in captions


def test_archive_page_search(data):
    at = run_app("views/archive.py")
    assert at.title[0].value == "Archive"
    at.text_input[0].input("soil").run()
    captions = " ".join(c.value for c in at.caption)
    assert "1 of 3 papers" in captions


def test_missing_data_shows_instructions(tmp_path, monkeypatch):
    import streamlit as st

    monkeypatch.setenv("RADAR_DATA_DIR", str(tmp_path / "nothing"))
    st.cache_data.clear()
    at = run_app()
    assert any("git worktree add data origin/data" in i.value for i in at.info)


# ---- Phase 3 pages --------------------------------------------------------------------------


@pytest.fixture
def eval_files(tmp_path, monkeypatch):
    import json

    from test_evaluation import NOW as EVAL_NOW
    from test_evaluation import labeled_setup

    from radar.evaluation.benchmark import run_benchmark
    from radar.evaluation.pool import write_pool

    cfg, rankings, pool, labels = labeled_setup(tmp_path / "cache")
    eval_dir = tmp_path / "eval"
    write_pool(eval_dir, pool)
    results = run_benchmark(cfg, rankings, pool, labels, now=EVAL_NOW)
    (eval_dir / "results.json").write_text(json.dumps(results))
    monkeypatch.setenv("RADAR_EVAL_DIR", str(eval_dir))
    monkeypatch.setenv("RADAR_DATA_DIR", str(tmp_path / "no-data"))
    return eval_dir, pool


def test_label_page_rates_papers_in_pool_order(eval_files):
    from radar.evaluation.pool import read_labels

    eval_dir, pool = eval_files
    at = run_app("views/label.py")
    assert at.title[0].value == "Label"
    first = min(pool, key=lambda r: r["position"])
    assert any(first["title"] in m.value for m in at.markdown)

    next(b for b in at.button if b.label.startswith("2 ·")).click().run()
    assert read_labels(eval_dir) == {first["id"]: 2}
    assert not any(first["title"] in m.value for m in at.markdown)  # moved on

    next(b for b in at.button if b.label.startswith("←")).click().run()
    assert any(first["title"] in m.value for m in at.markdown)  # back to re-rate
    next(b for b in at.button if b.label.startswith("0 ·")).click().run()
    assert read_labels(eval_dir) == {first["id"]: 0}


def test_metrics_page_shows_tuning_results_and_hides_test(eval_files):
    at = run_app("views/metrics.py")
    assert at.title[0].value == "Model & metrics"
    assert len(at.dataframe) == 1
    assert "bge-small:max-z" in at.dataframe[0].value["Method"].tolist()
    assert any("stay hidden" in c.value for c in at.caption)


def test_metrics_and_label_pages_without_files(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_EVAL_DIR", str(tmp_path / "empty"))
    assert any("radar eval pool" in i.value for i in run_app("views/label.py").info)
    assert any("radar eval benchmark" in i.value for i in run_app("views/metrics.py").info)
