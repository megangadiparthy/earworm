"""Two-stage search: Voyager nearest neighbours, then alignment re-ranking.

Stage 1 (candidate generation). Every tune is cut into overlapping windows of
8 collapsed notes, each turned into a 23-number vector (features.py), and all
of them go into a Voyager HNSW index (Spotify's open-source nearest-neighbour
library). A hum is cut into windows the same way; each hum window fetches its
nearest tune windows, and tunes collect soft votes. The best-voted tunes are
the candidates.

Stage 2 (re-ranking). Each candidate is aligned against the whole hum
(align.py) and the candidates are re-ordered by alignment score.

`Engine.search(..., exhaustive=True)` skips stage 1 and aligns against every
tune, which is the accuracy ceiling for stage 2 and the latency baseline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from voyager import Index, Space, StorageDataType

from .align import align_many
from .corpus import DEFAULT_DB, Tune
from .features import WINDOW, align_features, collapse, windows

DB_HOP = 2
N_CANDIDATES = 300
MIN_NOTES = 4               # distinct notes needed before a search is attempted
DEFAULT_INDEX = DEFAULT_DB.parent / "index"


@dataclass
class Hit:
    tune: int
    score: float


@dataclass
class Result:
    hits: list[Hit]
    candidates: int
    stage1_ms: float
    stage2_ms: float
    stage1_tunes: list[int] = field(default_factory=list)


class Engine:
    def __init__(self, tunes: list[Tune], index: Index, window_tune: np.ndarray, window_start: np.ndarray):
        self.tunes = tunes
        self.index = index
        self.window_tune = window_tune
        self.window_start = window_start
        feats = [align_features(t.pitches, t.beats) for t in tunes]
        self.t_int = [f[0] for f in feats]
        self.t_dur = [f[1] for f in feats]

    @classmethod
    def build(cls, tunes: list[Tune], m: int = 16, ef_construction: int = 200,
              storage: StorageDataType = StorageDataType.Float32) -> "Engine":
        vecs, wt, ws = [], [], []
        for k, t in enumerate(tunes):
            v, s = windows(t.pitches, t.beats, hop=DB_HOP)
            vecs.append(v)
            wt.append(np.full(len(s), k, np.int32))
            ws.append(s.astype(np.int32))
        vecs = np.concatenate(vecs)
        index = Index(Space.Euclidean, num_dimensions=vecs.shape[1], M=m, ef_construction=ef_construction,
                      storage_data_type=storage)
        index.add_items(vecs, ids=np.arange(len(vecs)))
        return cls(tunes, index, np.concatenate(wt), np.concatenate(ws))

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.index.save(str(directory / "windows.voy"))
        np.savez_compressed(directory / "windows.npz", tune=self.window_tune, start=self.window_start)

    @classmethod
    def load(cls, tunes: list[Tune], directory: Path) -> "Engine":
        directory = Path(directory)
        index = Index.load(str(directory / "windows.voy"))
        meta = np.load(directory / "windows.npz")
        return cls(tunes, index, meta["tune"], meta["start"])

    @classmethod
    def load_or_build(cls, tunes: list[Tune], directory: Path = DEFAULT_INDEX, progress=print) -> "Engine":
        directory = Path(directory)
        if (directory / "windows.voy").exists():
            return cls.load(tunes, directory)
        if progress:
            progress(f"Building the search index at {directory} (one time, under a minute)...")
        eng = cls.build(tunes)
        eng.save(directory)
        return eng

    def candidates(self, pitches, durations, n: int = 100, per_window: int = 60, ef: int = 200,
                   scale: float = 2.0) -> list[int]:
        """Stage 1: tunes ranked by soft votes from each hum window's nearest neighbours."""
        vecs, _ = windows(pitches, durations, hop=1)
        if len(vecs) == 0:
            return []
        ids, dist = self.index.query(vecs, k=per_window, query_ef=max(ef, per_window))
        votes: dict[int, float] = {}
        for row_ids, row_d in zip(ids, dist):
            best: dict[int, float] = {}
            for i, d in zip(row_ids.tolist(), row_d.tolist()):
                t = int(self.window_tune[i])
                w = float(np.exp(-d / scale))
                if w > best.get(t, 0.0):
                    best[t] = w
            for t, w in best.items():
                votes[t] = votes.get(t, 0.0) + w
        return [t for t, _ in sorted(votes.items(), key=lambda kv: -kv[1])[:n]]

    def search(self, pitches, durations, top: int = 10, n_candidates: int = N_CANDIDATES,
               exhaustive: bool = False, per_window: int = 60) -> Result:
        p, d = collapse(pitches, durations)
        if len(p) < MIN_NOTES:                    # not enough melody to say anything
            return Result([], 0, 0.0, 0.0)
        q_int, q_dur = align_features(p, d, collapsed=True)
        t0 = time.perf_counter()
        if exhaustive or len(p) < WINDOW:          # too short to window: align against everything
            cand = list(range(len(self.tunes)))
        else:
            cand = self.candidates(p, d, n=n_candidates, per_window=per_window)
        t1 = time.perf_counter()
        if not cand:
            return Result([], 0, (t1 - t0) * 1e3, 0.0)
        scores = align_many(q_int, q_dur, [self.t_int[c] for c in cand], [self.t_dur[c] for c in cand])
        # stage-1 order breaks ties (duplicates score identically)
        order = sorted(range(len(cand)), key=lambda i: (-round(float(scores[i]), 6), i))
        t2 = time.perf_counter()
        hits = [Hit(cand[i], float(scores[i])) for i in order[:top]]
        return Result(hits, len(cand), (t1 - t0) * 1e3, (t2 - t1) * 1e3, cand)
