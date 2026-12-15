"""Offline evaluation (Phase 3): backfill, rankers, pooling, labels and the benchmark.

The benchmark runs on a separate, frozen store of past weeks (by default `data/eval/`), so
the weekly pipeline never changes what is being measured. Its small, human-made artifacts
live in the repo under `eval/`: the pool to label, the labels and the results.
"""
