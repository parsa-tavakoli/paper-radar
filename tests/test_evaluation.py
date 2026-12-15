import math
from datetime import UTC, datetime, timedelta

import pytest
from conftest import FakeEmbedder, make_paper
from pydantic import ValidationError

from radar.arxiv_client import FetchResult
from radar.config import Config, EvalConfig
from radar.evaluation.backfill import read_backfill_state, run_backfill
from radar.evaluation.benchmark import (
    bootstrap_mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    run_benchmark,
)
from radar.evaluation.pool import (
    append_label,
    build_pool,
    progress,
    read_labels,
    read_pool,
    write_pool,
)
from radar.evaluation.rankers import (
    PRODUCTION,
    RANKER_NAMES,
    EvalScorer,
    WeekCorpus,
    bm25_scores,
    load_corpus,
    rank_order,
    rrf_scores,
)
from radar.evaluation.weeks import eval_weeks, split_weeks, week_bounds
from radar.store import Store

NOW = datetime(2026, 12, 14, 12, tzinfo=UTC)

# ---- weeks and config -----------------------------------------------------------------------


def test_eval_weeks_cross_the_year_boundary():
    cfg = EvalConfig(first_week="2026-W52", n_weeks=3, test_weeks=1)
    assert eval_weeks(cfg) == ["2026-W52", "2026-W53", "2027-W01"]  # 2026 has 53 ISO weeks
    assert split_weeks(cfg) == (["2026-W52", "2026-W53"], ["2027-W01"])


def test_week_bounds_are_monday_to_monday_utc():
    start, end = week_bounds("2026-W38")
    assert start == datetime(2026, 9, 14, tzinfo=UTC)
    assert end - start == timedelta(days=7)


@pytest.mark.parametrize(
    "bad", [{"first_week": "2026-38"}, {"n_weeks": 4, "test_weeks": 4}, {"first_week": "2026-W54"}]
)
def test_invalid_eval_config(bad):
    with pytest.raises(ValidationError):
        EvalConfig(**bad)


# ---- backfill -------------------------------------------------------------------------------


class WeekFetcher:
    """Three papers per requested window, published on the window's Tuesday."""

    def __init__(self):
        self.windows = []

    def fetch_window(self, categories, start, end):
        self.windows.append((start, end))
        day = start + timedelta(days=1)
        tag = start.strftime("%m%d")
        papers = [make_paper(f"26{tag[:2]}.{tag[2:]}{i}", published=day) for i in range(3)]
        return FetchResult(papers=papers, skipped=0, pages=1)


def eval_cfg(**kw):
    return Config.model_validate(
        {
            "categories": ["cs.LG"],
            "seed_papers": [{"id": "1706.03762"}],
            "keywords": ["diffusion model", "graph"],
            "eval": {"first_week": "2026-W38", "n_weeks": 3, "test_weeks": 1, **kw},
        }
    )


def test_backfill_fetches_each_week_once(tmp_path):
    store, fetcher = Store(tmp_path), WeekFetcher()
    report = run_backfill(eval_cfg(), store, fetcher, now=NOW)
    assert report.fetched_weeks == ["2026-W38", "2026-W39", "2026-W40"]
    assert report.papers == {"2026-W38": 3, "2026-W39": 3, "2026-W40": 3}
    assert set(read_backfill_state(store)) == set(report.fetched_weeks)

    again = run_backfill(eval_cfg(), store, fetcher, now=NOW)
    assert again.fetched_weeks == [] and len(again.skipped_weeks) == 3
    assert len(fetcher.windows) == 3

    run_backfill(eval_cfg(), store, fetcher, now=NOW, force=True)
    assert len(fetcher.windows) == 6


# ---- rankers --------------------------------------------------------------------------------


def test_bm25_prefers_documents_with_rare_query_terms():
    docs = ["a diffusion model for images", "a study of soil", "model model model", ""]
    s = bm25_scores(docs, ["diffusion", "model"])
    assert s[0] == s.max()
    assert s[1] == 0 and s[3] == 0
    assert s[2] > 0  # common term still counts, a little
    assert bm25_scores([], ["x"]).shape == (0,)


def test_rank_order_breaks_ties_by_id():
    assert rank_order(["b", "a", "c"], [1.0, 1.0, 2.0]) == [2, 1, 0]


def test_rrf_rewards_agreement():
    ids = ["a", "b", "c"]
    fused = rrf_scores(ids, [[3, 2, 1], [3, 1, 2]])
    assert rank_order(ids, fused)[0] == 0  # first in both lists


class NamedEmbedder(FakeEmbedder):
    def __init__(self, name):
        super().__init__()
        self.name = name


TOPICS = {
    "1706.03762": "attention transformer language",
    "2006.11239": "diffusion denoising image generation",
}


def corpus_week(week, docs):
    ids = sorted(docs)
    return WeekCorpus(
        week,
        ids,
        [1] * len(ids),
        [docs[i] for i in ids],
        [docs[i] for i in ids],
        [["A"]] * len(ids),
        ["cs.LG"] * len(ids),
    )


def make_scorer(tmp_path, weeks=("2026-W38", "2026-W39")):
    corpus = {
        w: corpus_week(
            w,
            {
                f"{w[-2:]}.0001": "diffusion denoising video generation",
                f"{w[-2:]}.0002": "transformer attention language model",
                f"{w[-2:]}.0003": "soil moisture farming sensors",
                f"{w[-2:]}.0004": "graph networks for molecules",
            },
        )
        for w in weeks
    }
    seeds = [{"id": i, "version": 1, "title": t, "abstract": t} for i, t in TOPICS.items()]
    embedders = {k: NamedEmbedder(f"fake-{k}") for k in ("minilm", "bge-small", "specter")}
    return EvalScorer(corpus, seeds, ["diffusion model", "graph"], embedders, tmp_path), corpus


def test_scorer_ranks_every_paper_with_every_ranker(tmp_path):
    scorer, corpus = make_scorer(tmp_path)
    rankings = scorer.rankings("2026-W38")
    assert set(rankings) == set(RANKER_NAMES)
    for ranking in rankings.values():
        assert sorted(ranking) == corpus["2026-W38"].ids
    # The two papers matching a seed come first, the two off-topic ones last.
    assert set(rankings[PRODUCTION][:2]) == {"38.0001", "38.0002"}
    assert rankings["bm25"][-1] in {"38.0002", "38.0003"}  # no keyword match


def test_scorer_needs_every_model(tmp_path):
    scorer, corpus = make_scorer(tmp_path)
    with pytest.raises(ValueError, match="specter"):
        EvalScorer(corpus, [], [], {"minilm": FakeEmbedder()}, tmp_path)


def test_load_corpus_requires_backfilled_weeks(tmp_path):
    store = Store(tmp_path)
    store.upsert([make_paper("2609.00001", published=datetime(2026, 9, 15, tzinfo=UTC))], NOW)
    assert len(load_corpus(store, ["2026-W38"])["2026-W38"]) == 1
    with pytest.raises(ValueError, match="2026-W39"):
        load_corpus(store, ["2026-W38", "2026-W39"])


# ---- pool and labels ------------------------------------------------------------------------


def test_pool_is_union_of_top_k_plus_random_sample(tmp_path):
    scorer, corpus = make_scorer(tmp_path)
    rankings = {w: scorer.rankings(w) for w in corpus}
    pool = build_pool(corpus, rankings, depth=1, random_per_week=1, seed=1)
    tops = {(w, r[0]) for w, rs in rankings.items() for r in rs.values()}
    assert tops <= {(p["week"], p["id"]) for p in pool}
    assert [p["position"] for p in pool] == list(range(len(pool)))
    assert all(sum(p["random_sample"] for p in pool if p["week"] == w) == 1 for w in corpus)
    assert "ranker" not in pool[0] and "score" not in pool[0]  # labels stay blind
    # Deterministic for a given seed.
    assert pool == build_pool(corpus, rankings, depth=1, random_per_week=1, seed=1)


def test_extending_the_pool_keeps_existing_rows(tmp_path):
    scorer, corpus = make_scorer(tmp_path)
    rankings = {w: scorer.rankings(w) for w in corpus}
    first = build_pool(corpus, rankings, depth=1, random_per_week=1, seed=1)
    write_pool(tmp_path, first)
    second = build_pool(
        corpus, rankings, depth=3, random_per_week=1, seed=99, existing=read_pool(tmp_path)
    )
    assert second[: len(first)] == first
    assert len(second) > len(first)
    assert sum(p["random_sample"] for p in second) == 2  # no new random draw


def test_labels_latest_wins_and_progress(tmp_path):
    append_label(tmp_path, "a", 2, now=NOW)
    append_label(tmp_path, "b", 0, now=NOW)
    append_label(tmp_path, "a", 1, now=NOW)
    assert read_labels(tmp_path) == {"a": 1, "b": 0}
    with pytest.raises(ValueError):
        append_label(tmp_path, "c", 3)
    pool = [{"week": "W1", "id": "a"}, {"week": "W1", "id": "z"}, {"week": "W2", "id": "b"}]
    assert progress(pool, read_labels(tmp_path)) == {"W1": (1, 2), "W2": (1, 1)}


# ---- metrics --------------------------------------------------------------------------------


def test_ndcg():
    labels = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], labels) == pytest.approx(1.0)
    assert ndcg_at_k(["c", "b", "a"], labels) < ndcg_at_k(["b", "a", "c"], labels) < 1
    assert ndcg_at_k(["x", "a"], labels) < 1  # unlabeled counts as not relevant
    assert math.isnan(ndcg_at_k(["a"], {"a": 0}))


def test_precision_and_recall():
    labels = {"a": 2, "b": 1, "c": 0, "d": 1}
    assert precision_at_k(["a", "c"], labels, k=2) == 0.5
    assert recall_at_k(["a", "c"], labels, k=2) == pytest.approx(1 / 3)
    assert math.isnan(recall_at_k(["a"], {"a": 0}))


def test_bootstrap_interval_contains_the_mean():
    b = bootstrap_mean([0.2, 0.4, 0.6, float("nan"), None])
    assert b["n"] == 3 and b["mean"] == pytest.approx(0.4)
    assert b["lo"] <= b["mean"] <= b["hi"]
    assert bootstrap_mean([0.2, 0.4, 0.6]) == bootstrap_mean([0.2, 0.4, 0.6])
    assert bootstrap_mean([])["mean"] is None


def labeled_setup(tmp_path):
    scorer, corpus = make_scorer(tmp_path, weeks=("2026-W38", "2026-W39", "2026-W40"))
    rankings = {w: scorer.rankings(w) for w in corpus}
    pool = build_pool(corpus, rankings, depth=4, random_per_week=2, seed=1)
    words = {
        pid: corpus[w].titles[corpus[w].ids.index(pid)] for w in corpus for pid in corpus[w].ids
    }
    labels = {
        p["id"]: 2 if "diffusion" in words[p["id"]] else 1 if "transformer" in words[p["id"]] else 0
        for p in pool
        if p["week"] != "2026-W39"  # W39 left unfinished
    }
    return EvalConfig(first_week="2026-W38", n_weeks=3, test_weeks=1), rankings, pool, labels


def test_benchmark_uses_only_complete_weeks_and_hides_test(tmp_path):
    cfg, rankings, pool, labels = labeled_setup(tmp_path)
    r = run_benchmark(cfg, rankings, pool, labels, now=NOW)
    assert r["labeled_weeks"] == {"tune": ["2026-W38"], "test": ["2026-W40"]}
    assert {row["week"] for row in r["per_week"]} == {"2026-W38"}  # test not revealed
    assert "test" not in r["summary"] and not r["test_revealed"]
    prod = r["summary"]["tune"][PRODUCTION]
    assert prod["delta_ndcg@10"]["mean"] == 0
    assert 0 <= prod["ndcg@10"]["mean"] <= 1
    assert r["base_rate"]["tune"]["n"] == 2


def test_benchmark_final_reveals_test_weeks(tmp_path):
    cfg, rankings, pool, labels = labeled_setup(tmp_path)
    r = run_benchmark(cfg, rankings, pool, labels, final=True, now=NOW)
    assert r["test_revealed"]
    assert {row["week"] for row in r["per_week"]} == {"2026-W38", "2026-W40"}
    assert set(r["summary"]["test"]) == set(RANKER_NAMES)
