import numpy as np
from conftest import FakeEmbedder

from radar.embed import EmbeddingCache, cache_name, embed_with_cache


def rows(*specs):
    return [(pid, v, f"title {text}", f"abstract {text}") for pid, v, text in specs]


def test_cache_name_is_filesystem_safe():
    assert cache_name("BAAI/bge-small-en-v1.5") == "BAAI__bge-small-en-v1.5"


def test_cache_roundtrip_float16(tmp_path):
    cache = EmbeddingCache(tmp_path, "m")
    vec = np.random.default_rng(0).normal(size=32).astype(np.float32)
    vec /= np.linalg.norm(vec)
    cache.write("2026-W47", {"a": (2, vec)})
    version, back = cache.read("2026-W47")["a"]
    assert version == 2
    assert back.dtype == np.float32
    assert np.abs(back - vec).max() < 1e-3


def test_only_missing_papers_are_embedded(tmp_path):
    cache, emb = EmbeddingCache(tmp_path, "m"), FakeEmbedder()
    first, n1 = embed_with_cache(cache, "k", emb, rows(("a", 1, "cats"), ("b", 1, "dogs")))
    second, n2 = embed_with_cache(
        cache, "k", emb, rows(("a", 1, "cats"), ("b", 1, "dogs"), ("c", 1, "fish"))
    )
    assert (n1, n2) == (2, 1)
    assert len(emb.encoded) == 3
    assert np.allclose(first, second[:2], atol=1e-3)
    assert second.shape == (3, emb.dim)


def test_new_version_is_reembedded(tmp_path):
    cache, emb = EmbeddingCache(tmp_path, "m"), FakeEmbedder()
    embed_with_cache(cache, "k", emb, rows(("a", 1, "cats")))
    _, n = embed_with_cache(cache, "k", emb, rows(("a", 2, "cats and more")))
    assert n == 1
    assert cache.read("k")["a"][0] == 2


def test_unchanged_partition_file_is_not_rewritten(tmp_path):
    cache, emb = EmbeddingCache(tmp_path, "m"), FakeEmbedder()
    embed_with_cache(cache, "k", emb, rows(("a", 1, "cats")))
    path = tmp_path / "embeddings" / "m" / "k.parquet"
    before = path.stat().st_mtime_ns, path.read_bytes()

    _, n = embed_with_cache(cache, "k", emb, rows(("a", 1, "cats")))

    assert n == 0
    assert (path.stat().st_mtime_ns, path.read_bytes()) == before


def test_rows_order_is_preserved(tmp_path):
    cache, emb = EmbeddingCache(tmp_path, "m"), FakeEmbedder()
    embed_with_cache(cache, "k", emb, rows(("a", 1, "cats"), ("b", 1, "dogs")))
    reordered, _ = embed_with_cache(cache, "k", emb, rows(("b", 1, "dogs"), ("a", 1, "cats")))
    expected = emb.encode(["title dogs abstract dogs"])[0]
    assert np.allclose(reordered[0], expected, atol=1e-3)


def test_empty_rows(tmp_path):
    matrix, n = embed_with_cache(EmbeddingCache(tmp_path, "m"), "k", FakeEmbedder(), [])
    assert matrix.shape == (0, FakeEmbedder.dim) and n == 0
