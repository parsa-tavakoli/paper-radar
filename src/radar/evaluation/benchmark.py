"""Metrics and the benchmark run.

Per week (one week = one "query"), each ranker is scored on its top papers:

- nDCG@10: graded (gain 2^label - 1), so a "very relevant" paper at rank 1 counts most.
  1.0 means the best possible top 10 given the labels.
- P@10: share of the top 10 rated relevant (label >= 1).
- R@20: share of the week's known relevant papers that appear in the top 20.

Only fully labeled weeks count. The mean over weeks gets a bootstrap 95% interval
(resampling weeks), and each ranker's difference to production gets a paired bootstrap
interval: if that interval excludes 0, the difference is unlikely to be noise.

Methods are compared on the tuning weeks. The test weeks stay hidden until `final=True`,
which should be run once, after the choice is made.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np

from radar.config import EvalConfig
from radar.evaluation.rankers import PRODUCTION, RANKERS, RankerSpec
from radar.evaluation.weeks import split_weeks

RELEVANT = 1  # label >= RELEVANT counts as relevant for P@k and R@k
METRICS = ("ndcg@10", "p@10", "r@20")


def _gain(label: int) -> float:
    return 2.0**label - 1.0


def ndcg_at_k(ranking: Sequence[str], labels: Mapping[str, int], k: int = 10) -> float:
    """Unlabeled papers count as not relevant (pooling assumption)."""
    dcg = sum(_gain(labels.get(pid, 0)) / math.log2(i + 2) for i, pid in enumerate(ranking[:k]))
    ideal = sorted((_gain(v) for v in labels.values()), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else float("nan")


def precision_at_k(ranking: Sequence[str], labels: Mapping[str, int], k: int = 10) -> float:
    top = ranking[:k]
    return sum(labels.get(pid, 0) >= RELEVANT for pid in top) / k if top else float("nan")


def recall_at_k(ranking: Sequence[str], labels: Mapping[str, int], k: int = 20) -> float:
    relevant = {pid for pid, v in labels.items() if v >= RELEVANT}
    if not relevant:
        return float("nan")
    return len(relevant.intersection(ranking[:k])) / len(relevant)


def week_metrics(ranking: Sequence[str], labels: Mapping[str, int]) -> dict[str, float]:
    return {
        "ndcg@10": ndcg_at_k(ranking, labels, 10),
        "p@10": precision_at_k(ranking, labels, 10),
        "r@20": recall_at_k(ranking, labels, 20),
    }


def bootstrap_mean(
    values: Sequence[float], *, n: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float | None]:
    """Mean with a percentile bootstrap interval; undefined weeks (None/NaN) are dropped."""
    v = np.asarray([x for x in values if x is not None and not math.isnan(x)], dtype=np.float64)
    if len(v) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(v))}


def _round(d: dict[str, Any]) -> dict[str, Any]:
    """Rounded for the JSON file; NaN (undefined, e.g. no relevant papers) becomes None."""
    return {
        k: (None if math.isnan(v) else round(v, 4)) if isinstance(v, float) else v
        for k, v in d.items()
    }


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _summarize(
    per_week: list[dict[str, Any]], weeks: Sequence[str], rankers: Sequence[RankerSpec], seed: int
) -> dict[str, Any]:
    rows = [r for r in per_week if r["week"] in weeks]
    by = {(r["ranker"], r["week"]): r for r in rows}
    out: dict[str, Any] = {}
    for spec in rankers:
        entry: dict[str, Any] = {}
        for m in METRICS:
            entry[m] = _round(bootstrap_mean([by[(spec.name, w)][m] for w in weeks], seed=seed))
        diffs = [
            _diff(by[(spec.name, w)]["ndcg@10"], by[(PRODUCTION, w)]["ndcg@10"]) for w in weeks
        ]
        entry["delta_ndcg@10"] = _round(bootstrap_mean(diffs, seed=seed))
        out[spec.name] = entry
    return out


def _base_rate(pool: Sequence[dict], labels: Mapping[str, int], weeks: Sequence[str]) -> dict:
    sample = [labels[r["id"]] for r in pool if r["random_sample"] and r["week"] in weeks]
    n = len(sample)
    return {
        "n": n,
        "relevant": round(sum(v >= 1 for v in sample) / n, 4) if n else None,
        "very_relevant": round(sum(v == 2 for v in sample) / n, 4) if n else None,
    }


def run_benchmark(
    cfg: EvalConfig,
    rankings: Mapping[str, Mapping[str, Sequence[str]]],
    pool: Sequence[dict],
    labels: Mapping[str, int],
    *,
    final: bool = False,
    rankers: Sequence[RankerSpec] = RANKERS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Benchmark results as a JSON-ready dict. `rankings[week][ranker]` ranks the week."""
    tune, test = split_weeks(cfg)
    complete = [
        w
        for w in tune + test
        if (week_pool := [r for r in pool if r["week"] == w])
        and all(r["id"] in labels for r in week_pool)
    ]
    reveal = set(tune) | (set(test) if final else set())
    per_week = []
    for week in complete:
        if week not in reveal:
            continue
        week_labels = {r["id"]: labels[r["id"]] for r in pool if r["week"] == week}
        for spec in rankers:
            m = week_metrics(rankings[week][spec.name], week_labels)
            per_week.append({"week": week, "ranker": spec.name, **_round(m)})

    tune_done = [w for w in tune if w in complete]
    test_done = [w for w in test if w in complete]
    results: dict[str, Any] = {
        "generated_at": (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds"),
        "production": PRODUCTION,
        "rankers": [{"name": r.name, "description": r.description} for r in rankers],
        "weeks": {"tune": tune, "test": test},
        "labeled_weeks": {"tune": tune_done, "test": test_done},
        "labels": len([r for r in pool if r["id"] in labels]),
        "pool": len(pool),
        "test_revealed": final,
        "per_week": per_week,
        "summary": {
            "tune": _summarize(per_week, tune_done, rankers, cfg.seed) if tune_done else None
        },
        "base_rate": {"tune": _base_rate(pool, labels, tune_done)},
    }
    if final:
        results["summary"]["test"] = (
            _summarize(per_week, test_done, rankers, cfg.seed) if test_done else None
        )
        results["base_rate"]["test"] = _base_rate(pool, labels, test_done)
    return results
