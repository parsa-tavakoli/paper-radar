import numpy as np
import pyarrow.parquet as pq
import pytest

from radar.rank import Calibration, ScoreStore, score_vectors


def unit(*v):
    a = np.array(v, dtype=np.float32)
    return a / np.linalg.norm(a)


SEEDS = np.stack([unit(1, 0, 0), unit(0, 1, 0)])


def test_score_is_max_similarity_and_nearest_seed():
    papers = np.stack([unit(1, 0.1, 0), unit(0.1, 1, 0), unit(0, 0, 1)])
    r = score_vectors(papers, SEEDS)
    score, nearest, centroid = r.score, r.nearest, r.centroid
    assert list(nearest[:2]) == [0, 1]
    assert score[0] > 0.99 and score[1] > 0.99
    assert score[2] == pytest.approx(0.0, abs=1e-6)
    # A paper squarely on one topic beats the centroid view of it.
    assert score[0] > centroid[0]


def test_max_rewards_one_strong_match_over_a_blend():
    focused = unit(1, 0, 0)
    blend = unit(1, 1, 0)
    r = score_vectors(np.stack([focused, blend]), SEEDS)
    s, c = r.score, r.centroid
    assert s[0] > s[1]  # max-similarity prefers the on-topic paper
    assert c[1] > c[0]  # the centroid prefers the in-between paper


def test_no_seeds_is_an_error():
    with pytest.raises(ValueError):
        score_vectors(np.zeros((1, 3), np.float32), np.zeros((0, 3), np.float32))


def test_score_store_write_and_is_current(tmp_path):
    store = ScoreStore(tmp_path)
    vectors = np.stack([unit(0, 1, 0), unit(1, 0, 0)])
    cal = Calibration("p1", np.zeros(2, np.float32), np.ones(2, np.float32))
    store.write("2026-W47", ["b", "a"], vectors, SEEDS, ["seedX", "seedY"], cal)

    table = pq.read_table(tmp_path / "scores" / "2026-W47.parquet").to_pydict()
    assert table["id"] == ["a", "b"]  # sorted for stable files
    assert table["nearest_seed"] == ["seedX", "seedY"]
    assert store.is_current("2026-W47", ["a", "b"], "p1")
    assert not store.is_current("2026-W47", ["a", "b"], "p2")  # profile changed
    assert not store.is_current("2026-W47", ["a", "b", "c"], "p1")  # new paper
    assert not store.is_current("2026-W48", ["a"], "p1")  # no file


def test_calibration_lets_a_standout_in_a_diverse_area_beat_a_crowded_area():
    # Seed 0 sits in a crowded area: most papers are fairly close to it.
    # Seed 1 sits in a diverse area: papers are usually far from it.
    rng = np.random.default_rng(0)
    crowd = [unit(1, 0.4 + 0.1 * rng.random(), 0.3) for _ in range(50)]
    typical = unit(1, 0.45, 0.3)  # an ordinary paper of the crowded area
    standout = unit(0.6, 1, 0.3)  # unusually close to seed 1
    corpus = np.stack([*crowd, standout])
    raw = score_vectors(np.stack([typical, standout]), SEEDS)
    assert raw.score[0] > raw.score[1]  # raw similarity favours the crowd

    cal = Calibration.fit("p", corpus, SEEDS)
    z = score_vectors(np.stack([typical, standout]), SEEDS, cal)
    assert z.score[1] > z.score[0]
    assert list(z.nearest) == [0, 1]
    assert z.similarity[1] == pytest.approx(float(standout @ SEEDS[1]), abs=1e-6)


def test_calibration_save_load_roundtrip(tmp_path):
    corpus = np.stack([unit(1, 0.2, 0), unit(0.2, 1, 0), unit(0.5, 0.5, 0.5)])
    cal = Calibration.fit("p", corpus, SEEDS)
    cal.save(tmp_path / "c.json")
    back = Calibration.load(tmp_path / "c.json")
    assert back.profile == "p"
    assert np.allclose(back.mean, cal.mean, atol=1e-5)
    assert Calibration.load(tmp_path / "missing.json") is None
