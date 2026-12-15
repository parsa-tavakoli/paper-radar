"""The pool: the papers you label, and the labels themselves.

Rating every paper of a week (~3,000) is impossible, so each week's pool is the union of
every ranker's top `pool_depth` plus a random sample of the whole week (standard pooling,
as in TREC). The random sample estimates how many relevant papers a week has at all and
catches relevant papers that every ranker missed.

The pool is shuffled within each week and stores no ranker names or scores, so labels
can't be biased toward a method. Rebuilding never drops or reorders papers already in the
pool: new candidates (e.g. from a ranker added later) are appended at the end.
"""

from __future__ import annotations

import csv
import random
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from radar.evaluation.rankers import WeekCorpus
from radar.store import write_table_atomic

POOL_FILE = "pool.parquet"
LABELS_FILE = "labels.csv"
RESULTS_FILE = "results.json"

LABEL_VALUES = (0, 1, 2)

# Shown on the Label page; the same rule for every paper keeps the labels consistent.
LABELING_GUIDE = """\
**Question:** would this paper belong in a weekly AI/ML reading list built around the
seed topics? Judge the *topic* from the title and abstract, not the paper's quality, and
not whether you understand every detail.

Seed topics: language models (LLMs, reasoning, fine-tuning, RLHF), generative models
(diffusion), vision (foundation models, segmentation, self-supervised learning,
image-text models like CLIP), reinforcement learning, graph neural networks,
interpretability.

- **2 · Very relevant:** a method, model or finding squarely about a seed topic. You'd
  want to skim it.
- **1 · Somewhat relevant:** uses these methods for another field (e.g. diffusion for
  medical images), or is about a neighbouring ML topic.
- **0 · Not relevant:** a different topic: other fields, robotics hardware, pure math,
  surveys of unrelated areas.

Unsure between two? Pick the lower one. Aim for about 10 seconds per paper.
Keys: **0**, **1**, **2** to rate, **B** to go back.
"""

POOL_SCHEMA = pa.schema(
    [
        ("position", pa.int32()),  # labeling order
        ("week", pa.string()),
        ("id", pa.string()),
        ("title", pa.string()),
        ("abstract", pa.string()),
        ("authors", pa.list_(pa.string())),
        ("primary_category", pa.string()),
        ("random_sample", pa.bool_()),  # drawn uniformly from the week (for the base rate)
    ]
)


def read_pool(eval_dir: Path | str) -> list[dict]:
    path = Path(eval_dir) / POOL_FILE
    return pq.read_table(path).to_pylist() if path.exists() else []


def build_pool(
    corpus: Mapping[str, WeekCorpus],
    rankings: Mapping[str, Mapping[str, Sequence[str]]],
    *,
    depth: int,
    random_per_week: int,
    seed: int,
    existing: Sequence[dict] = (),
) -> list[dict]:
    """The pool rows, existing ones first and unchanged.

    `rankings[week][ranker]` is a full ranking, best first.
    """
    rows = [dict(r) for r in sorted(existing, key=lambda r: r["position"])]
    seen = {(r["week"], r["id"]) for r in rows}
    sampled_weeks = {r["week"] for r in rows if r["random_sample"]}
    position = max((r["position"] for r in rows), default=-1) + 1

    for week in sorted(corpus):
        c = corpus[week]
        index = {pid: i for i, pid in enumerate(c.ids)}
        rng = random.Random(f"{seed}:{week}")
        candidates = {pid for ranking in rankings[week].values() for pid in ranking[:depth]}
        sample: set[str] = set()
        if week not in sampled_weeks:
            sample = set(rng.sample(c.ids, min(random_per_week, len(c.ids))))
        new = sorted((candidates | sample) - {pid for w, pid in seen if w == week})
        rng.shuffle(new)
        for pid in new:
            i = index[pid]
            rows.append(
                {
                    "position": position,
                    "week": week,
                    "id": pid,
                    "title": c.titles[i],
                    "abstract": c.abstracts[i],
                    "authors": list(c.authors[i]),
                    "primary_category": c.categories[i],
                    "random_sample": pid in sample,
                }
            )
            position += 1
        # A random pick that a ranker had already put in the pool still counts as sampled.
        for r in rows:
            if r["week"] == week and r["id"] in sample:
                r["random_sample"] = True
    return rows


def write_pool(eval_dir: Path | str, rows: Sequence[dict]) -> None:
    table = pa.Table.from_pylist(list(rows), schema=POOL_SCHEMA)
    write_table_atomic(table, Path(eval_dir) / POOL_FILE)


# ---- labels ---------------------------------------------------------------------------------


def read_labels(eval_dir: Path | str) -> dict[str, int]:
    """arXiv ID -> label. The file is append-only; the latest line for an ID wins."""
    path = Path(eval_dir) / LABELS_FILE
    if not path.exists():
        return {}
    labels: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[row["id"]] = int(row["label"])
    return labels


def append_label(
    eval_dir: Path | str, paper_id: str, label: int, now: datetime | None = None
) -> None:
    if label not in LABEL_VALUES:
        raise ValueError(f"label must be one of {LABEL_VALUES}, got {label!r}")
    path = Path(eval_dir) / LABELS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    stamp = (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["id", "label", "labeled_at"])
        writer.writerow([paper_id, label, stamp])


def progress(pool: Sequence[dict], labels: Mapping[str, int]) -> dict[str, tuple[int, int]]:
    """week -> (labeled, total) pool papers."""
    out: dict[str, list[int]] = {}
    for r in pool:
        done_total = out.setdefault(r["week"], [0, 0])
        done_total[1] += 1
        done_total[0] += r["id"] in labels
    return {w: (d, t) for w, (d, t) in sorted(out.items())}
