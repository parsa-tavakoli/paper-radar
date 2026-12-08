"""Scoring papers against the interest profile.

Raw cosine similarity is not comparable across seed papers: a seed in a crowded,
homogeneous area (e.g. diffusion models) gives *every* paper in that area a high
similarity, while a standout paper near a seed in a diverse area scores lower in
absolute terms. Each seed's similarities are therefore standardized against how papers
typically relate to that seed:

    z[paper, seed] = (cos(paper, seed) - mean_seed) / std_seed

score          = max over seeds of z: how unusually close the paper is to its best seed.
nearest_seed   = the seed behind `score`, shown on the dashboard as the reason.
similarity     = raw cosine similarity to that seed, for display.
centroid_score = cosine similarity to the mean of the seeds, kept for the Phase 3
                 benchmark, which compares scoring rules.

The per-seed mean and std are computed once per profile from the papers stored at that
time and saved with the seeds, so scores stay stable as new weeks arrive.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from radar.store import write_table_atomic

SCORE_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("score", pa.float32()),
        ("similarity", pa.float32()),
        ("centroid_score", pa.float32()),
        ("nearest_seed", pa.string()),
        ("profile", pa.string()),
    ]
)


@dataclass(frozen=True)
class Calibration:
    profile: str
    mean: np.ndarray  # per seed
    std: np.ndarray  # per seed

    @classmethod
    def fit(cls, profile: str, vectors: np.ndarray, seed_vectors: np.ndarray) -> Calibration:
        if vectors.shape[0] < 2:
            raise ValueError("need at least 2 stored papers to calibrate the profile")
        sims = vectors @ seed_vectors.T
        std = sims.std(axis=0)
        return cls(profile, sims.mean(axis=0), np.where(std > 1e-6, std, 1.0))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "profile": self.profile,
            "mean": [round(float(x), 6) for x in self.mean],
            "std": [round(float(x), 6) for x in self.std],
        }
        path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Calibration | None:
        if not path.exists():
            return None
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(d["profile"], np.array(d["mean"], np.float32), np.array(d["std"], np.float32))


@dataclass(frozen=True)
class Scores:
    score: np.ndarray
    nearest: np.ndarray  # index into the seeds
    similarity: np.ndarray
    centroid: np.ndarray


def score_vectors(
    vectors: np.ndarray, seed_vectors: np.ndarray, calibration: Calibration | None = None
) -> Scores:
    """Score unit-length paper vectors against unit-length seed vectors.

    Without a calibration, `score` is the raw max cosine similarity.
    """
    if seed_vectors.shape[0] == 0:
        raise ValueError("the profile has no seed papers")
    sims = vectors @ seed_vectors.T
    z = sims if calibration is None else (sims - calibration.mean) / calibration.std
    nearest = z.argmax(axis=1)
    rows = np.arange(len(vectors))
    centroid = seed_vectors.mean(axis=0)
    centroid /= np.linalg.norm(centroid) or 1.0
    return Scores(z[rows, nearest], nearest, sims[rows, nearest], vectors @ centroid)


class ScoreStore:
    """scores/<partition key>.parquet, one row per paper."""

    def __init__(self, root: Path | str) -> None:
        self.dir = Path(root) / "scores"

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.parquet"

    def is_current(self, key: str, ids: list[str], profile: str) -> bool:
        """True if the stored scores cover exactly `ids` under `profile`."""
        path = self._path(key)
        if not path.exists():
            return False
        table = pq.read_table(path, columns=["id", "profile"]).to_pydict()
        return set(table["profile"]) == {profile} and sorted(table["id"]) == sorted(ids)

    def write(
        self,
        key: str,
        ids: list[str],
        vectors: np.ndarray,
        seed_vectors: np.ndarray,
        seed_ids: list[str],
        calibration: Calibration,
    ) -> None:
        s = score_vectors(vectors, seed_vectors, calibration)
        order = np.argsort(ids)
        table = pa.Table.from_pydict(
            {
                "id": [ids[i] for i in order],
                "score": np.round(s.score[order], 3).astype(np.float32),
                "similarity": np.round(s.similarity[order], 4).astype(np.float32),
                "centroid_score": np.round(s.centroid[order], 4).astype(np.float32),
                "nearest_seed": [seed_ids[s.nearest[i]] for i in order],
                "profile": [calibration.profile] * len(ids),
            },
            schema=SCORE_SCHEMA,
        )
        write_table_atomic(table, self._path(key))
