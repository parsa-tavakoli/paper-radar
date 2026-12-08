from datetime import UTC, datetime

import pytest
from conftest import FakeEmbedder, FakeIdFetcher, make_paper

from radar.arxiv_client import ArxivAPIError
from radar.config import Config
from radar.profile import profile_hash, read_seed_papers
from radar.score import run_score
from radar.store import Store

NOW = datetime(2026, 11, 30, 4, 17, tzinfo=UTC)
W47 = datetime(2026, 11, 17, tzinfo=UTC)
W48 = datetime(2026, 11, 24, tzinfo=UTC)


def paper(pid, published, words, version=1):
    p = make_paper(pid, version=version, published=published, title=words)
    return p.__class__(**{**{f: getattr(p, f) for f in p.__slots__}, "abstract": words})


SEEDS = {
    "1706.03762": paper(
        "1706.03762", datetime(2017, 6, 12, tzinfo=UTC), "attention transformer language"
    ),
    "2006.11239": paper(
        "2006.11239", datetime(2020, 6, 19, tzinfo=UTC), "diffusion denoising image generation"
    ),
    "1609.02907": paper(
        "1609.02907", datetime(2016, 9, 9, tzinfo=UTC), "graph convolutional networks nodes"
    ),
}


def cfg(*seed_ids):
    return Config.model_validate(
        {"categories": ["cs.LG"], "seed_papers": [{"id": i} for i in seed_ids]}
    )


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path)
    s.upsert(
        [
            paper("2611.00001", W47, "diffusion denoising video generation"),
            paper("2611.00002", W47, "transformer attention language model scaling"),
            paper("2611.00003", W48, "soil moisture farming sensors"),
        ],
        now=NOW,
    )
    return s


def snapshot(root):
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for d in ("scores", "embeddings", "seeds")
        for p in sorted((root / d).rglob("*"))
        if p.is_file()
    }


def test_scores_every_paper_with_nearest_seed(store):
    fetcher = FakeIdFetcher(SEEDS)
    report = run_score(cfg(*SEEDS), store, FakeEmbedder(), fetcher, now=NOW)

    assert (report.seeds, report.seeds_fetched, report.papers) == (3, 3, 3)
    assert report.embedded == 6  # 3 seeds + 3 papers
    rows = dict(
        (r[0], r[1:])
        for r in store.connect()
        .execute("SELECT id, nearest_seed, score FROM scores ORDER BY id")
        .fetchall()
    )
    assert rows["2611.00001"][0] == "2006.11239"  # diffusion paper -> DDPM seed
    assert rows["2611.00002"][0] == "1706.03762"  # transformer paper -> Transformer seed
    assert rows["2611.00003"][1] < rows["2611.00001"][1]  # off-topic paper ranks lower
    assert rows["2611.00003"][1] < rows["2611.00002"][1]


def test_second_run_changes_nothing(store):
    emb = FakeEmbedder()
    run_score(cfg(*SEEDS), store, emb, FakeIdFetcher(SEEDS), now=NOW)
    before = snapshot(store.root)
    fetcher = FakeIdFetcher(SEEDS)

    report = run_score(cfg(*SEEDS), store, emb, fetcher, now=NOW)

    assert (report.embedded, report.partitions_rescored, report.seeds_fetched) == (0, 0, 0)
    assert fetcher.requested == []
    assert snapshot(store.root) == before


def test_calibration_is_fit_once_per_profile(store):
    emb = FakeEmbedder()
    run_score(cfg(*SEEDS), store, emb, FakeIdFetcher(SEEDS), now=NOW)
    path = store.root / "seeds" / "calibration.json"
    before = path.read_bytes()
    store.upsert([paper("2611.00009", W48, "transformer language reasoning")], now=NOW)

    run_score(cfg(*SEEDS), store, emb, FakeIdFetcher(SEEDS), now=NOW)

    assert path.read_bytes() == before


def test_new_papers_rescore_only_their_week(store):
    emb = FakeEmbedder()
    run_score(cfg(*SEEDS), store, emb, FakeIdFetcher(SEEDS), now=NOW)
    store.upsert([paper("2611.00004", W48, "graph networks for molecules")], now=NOW)

    report = run_score(cfg(*SEEDS), store, emb, FakeIdFetcher(SEEDS), now=NOW)

    assert (report.embedded, report.partitions_rescored) == (1, 1)


def test_changing_seeds_rescores_everything_and_fetches_only_new_seed(store):
    emb = FakeEmbedder()
    two = ["1706.03762", "2006.11239"]
    first = run_score(cfg(*two), store, emb, FakeIdFetcher(SEEDS), now=NOW)
    fetcher = FakeIdFetcher(SEEDS)

    second = run_score(cfg(*SEEDS), store, emb, fetcher, now=NOW)

    assert fetcher.requested == [["1609.02907"]]
    assert second.profile != first.profile
    assert second.embedded == 1  # only the new seed; papers come from the cache
    assert second.partitions_rescored == 2


def test_removed_seed_is_dropped_from_stored_seeds(store):
    run_score(cfg(*SEEDS), store, FakeEmbedder(), FakeIdFetcher(SEEDS), now=NOW)
    run_score(cfg("1706.03762"), store, FakeEmbedder(), FakeIdFetcher(SEEDS), now=NOW)
    assert set(read_seed_papers(store)) == {"1706.03762"}
    seeds = store.connect().execute("SELECT DISTINCT nearest_seed FROM scores").fetchall()
    assert seeds == [("1706.03762",)]


def test_unknown_seed_id_fails(store):
    class Failing(FakeIdFetcher):
        def fetch_ids(self, ids):
            raise ArxivAPIError("arXiv returned no paper for: 9999.99999")

    with pytest.raises(ArxivAPIError):
        run_score(cfg("9999.99999"), store, FakeEmbedder(), Failing({}), now=NOW)


def test_profile_hash_changes_with_model_and_seeds():
    a = [{"id": "1", "version": 1}, {"id": "2", "version": 1}]
    assert profile_hash("m", a) == profile_hash("m", list(reversed(a)))
    assert profile_hash("m", a) != profile_hash("other", a)
    assert profile_hash("m", a) != profile_hash("m", a[:1])
    assert profile_hash("m", a) != profile_hash("m", [a[0], {"id": "2", "version": 2}])


def test_score_run_is_logged(store):
    run_score(cfg(*SEEDS), store, FakeEmbedder(), FakeIdFetcher(SEEDS), now=NOW)
    run = store.read_runs()[-1]
    assert run["step"] == "score" and run["papers"] == 3
