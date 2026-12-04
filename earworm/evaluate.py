"""The evaluation behind the README.

Queries: 200 hums per singer level, each of a different tune, drawn from
tunes that were NOT used while tuning the transcription settings (the 97
pilot tunes are excluded). Each hum is about 7 seconds.

For every hum:
  * three transcriptions: the sung notes themselves ("perfect transcription",
    the ceiling), Spotify's Basic Pitch, and the pYIN baseline;
  * two searches each: the two-stage search (Voyager + alignment) and
    alignment against every tune (the exhaustive baseline).
A search counts as correct at rank k if a tune with the same melody (same
group) is among the first k results.

Also: accuracy against hum length (3 to 10 seconds), and a Voyager index stored
as 8-bit floats (E4M3) instead of 32-bit, to see what the 4x smaller index costs.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .corpus import DEFAULT_DB, Tune, load
from .hum import SINGERS, hum, sing
from .search import DEFAULT_INDEX, Engine

LEVELS = ("good", "average", "rough")
TRANSCRIBERS = ("perfect", "basic_pitch", "pyin")
PILOT_SEEDS = ((0, 60), (0, 40))        # the pilot draws used while tuning; excluded here

_state: dict = {}


def representatives(tunes: list[Tune]) -> list[int]:
    first: dict[int, int] = {}
    for i, t in enumerate(tunes):
        first.setdefault(t.group, i)
    return list(first.values())


def pilot_tunes(tunes: list[Tune]) -> set[int]:
    reps = representatives(tunes)
    out: set[int] = set()
    for seed, n in PILOT_SEEDS:
        out |= set(int(x) for x in np.random.default_rng(seed).choice(reps, n, replace=False))
    return out


def query_tunes(tunes: list[Tune], n: int, seed: int) -> list[int]:
    pool = sorted(set(representatives(tunes)) - pilot_tunes(tunes))
    return [int(x) for x in np.random.default_rng(seed).choice(pool, n, replace=False)]


def hum_seed(level: str, tune: int, seconds: float = 7.0) -> int:
    return 1_000_003 * (LEVELS.index(level) + 1) + 7919 * int(seconds * 10) + tune


def _init(db: str, index: str):
    tunes = load(Path(db))
    _state["tunes"] = tunes
    _state["engine"] = Engine.load(tunes, Path(index))


def _rank(tunes, hits, group):
    for r, h in enumerate(hits, start=1):
        if tunes[h.tune].group == group:
            return r
    return None


def _main_query(args):
    from .transcribe import basic_pitch, pyin
    level, tune_idx = args
    tunes, eng = _state["tunes"], _state["engine"]
    t = tunes[tune_idx]
    h = hum(t.pitches, t.beats, SINGERS[level], seed=hum_seed(level, tune_idx))
    out = {"level": level, "tune": tune_idx, "seconds": float(len(h.audio) / h.sr), "notes_in_excerpt": h.n_notes}
    for name in TRANSCRIBERS:
        t0 = time.perf_counter()
        if name == "perfect":
            notes = (h.sung_pitches, h.sung_seconds)
        elif name == "basic_pitch":
            notes = basic_pitch(h.audio, h.sr)
        else:
            notes = pyin(h.audio, h.sr)
        tx_ms = (time.perf_counter() - t0) * 1e3
        two = eng.search(*notes, top=10)
        full = eng.search(*notes, top=10, exhaustive=True)
        out[name] = {
            "notes": len(notes[0]), "transcribe_ms": tx_ms,
            "rank": _rank(tunes, two.hits, t.group), "stage1_hit": any(tunes[c].group == t.group for c in two.stage1_tunes),
            "stage1_ms": two.stage1_ms, "stage2_ms": two.stage2_ms,
            "exhaustive_rank": _rank(tunes, full.hits, t.group), "exhaustive_ms": full.stage1_ms + full.stage2_ms,
        }
    return out


def _length_query(args):
    from .transcribe import basic_pitch
    seconds, tune_idx = args
    tunes, eng = _state["tunes"], _state["engine"]
    t = tunes[tune_idx]
    h = hum(t.pitches, t.beats, SINGERS["average"], seed=hum_seed("average", tune_idx, seconds), seconds=seconds)
    res = eng.search(*basic_pitch(h.audio, h.sr), top=10)
    return {"seconds": seconds, "tune": tune_idx, "rank": _rank(tunes, res.hits, t.group)}


def _wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [math.nan, math.nan]
    z = 1.96
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def _summ(ranks: list, extra: dict | None = None) -> dict:
    n = len(ranks)
    top1 = sum(r == 1 for r in ranks)
    top10 = sum(r is not None for r in ranks)
    out = {"n": n, "top1": round(top1 / n, 3), "top1_ci": _wilson(top1, n), "top10": round(top10 / n, 3),
           "top10_ci": _wilson(top10, n), "mrr10": round(float(np.mean([1 / r if r else 0 for r in ranks])), 3)}
    out.update(extra or {})
    return out


def summarize(rows: list[dict]) -> dict:
    out = {}
    for level in LEVELS:
        rs = [r for r in rows if r["level"] == level]
        out[level] = {}
        for name in TRANSCRIBERS:
            x = [r[name] for r in rs]
            out[level][name] = {
                "two_stage": _summ([q["rank"] for q in x], {
                    "stage1_recall": round(float(np.mean([q["stage1_hit"] for q in x])), 3),
                    "search_ms_median": round(float(np.median([q["stage1_ms"] + q["stage2_ms"] for q in x])), 1),
                    "search_ms_p95": round(float(np.percentile([q["stage1_ms"] + q["stage2_ms"] for q in x], 95)), 1)}),
                "exhaustive": _summ([q["exhaustive_rank"] for q in x], {
                    "search_ms_median": round(float(np.median([q["exhaustive_ms"] for q in x])), 1)}),
                "transcribe_ms_median": round(float(np.median([q["transcribe_ms"] for q in x])), 1),
            }
    return out


def storage_experiment(tunes, eng_f32: Engine, queries: list[tuple[str, int]]) -> dict:
    """Voyager E4M3 (8-bit float) storage vs Float32, on perfect transcriptions."""
    from voyager import StorageDataType
    t0 = time.perf_counter()
    eng8 = Engine.build(tunes, storage=StorageDataType.E4M3)
    build_s = time.perf_counter() - t0
    res = {}
    for name, eng in (("float32", eng_f32), ("e4m3", eng8)):
        ranks, hits, ms = [], [], []
        for level, ti in queries:
            t = tunes[ti]
            p, d, *_ = sing(t.pitches, t.beats, SINGERS[level], np.random.default_rng(hum_seed(level, ti)))
            r = eng.search(p, d, top=10)
            ranks.append(_rank(tunes, r.hits, t.group))
            hits.append(any(tunes[c].group == t.group for c in r.stage1_tunes))
            ms.append(r.stage1_ms)
        res[name] = _summ(ranks, {"stage1_recall": round(float(np.mean(hits)), 3),
                                  "stage1_ms_median": round(float(np.median(ms)), 2)})
    res["e4m3_build_seconds"] = round(build_s, 1)
    return res, eng8


def stage1_sweep(tunes, eng: Engine, queries: list[tuple[str, int]]) -> list[dict]:
    """Accuracy against latency for different stage-1 settings (perfect transcriptions,
    average singers), with alignment against every tune as the end point."""
    sung = []
    for level, ti in queries:
        t = tunes[ti]
        p, d, *_ = sing(t.pitches, t.beats, SINGERS[level], np.random.default_rng(hum_seed(level, ti)))
        sung.append((p, d, t.group))
    out = []
    settings = [(30, 50), (60, 100), (60, 300), (150, 1000), (300, 3000), (None, None)]
    for per_window, n in settings:
        ranks, ms, ncand = [], [], []
        for p, d, g in sung:
            if per_window is None:
                r = eng.search(p, d, top=10, exhaustive=True)
            else:
                r = eng.search(p, d, top=10, n_candidates=n, per_window=per_window)
            ranks.append(_rank(tunes, r.hits, g))
            ms.append(r.stage1_ms + r.stage2_ms)
            ncand.append(r.candidates)
        # "candidates" is the cap; fewer tunes may receive votes, so also record what was actually re-ranked
        out.append(_summ(ranks, {"per_window": per_window, "candidates": n or len(tunes),
                                 "candidates_median": int(np.median(ncand)),
                                 "search_ms_median": round(float(np.median(ms)), 1)}))
    return out


def rerun_sweep(out_dir: str = "results", per_level: int = 200, db: Path = DEFAULT_DB,
                index: Path = DEFAULT_INDEX) -> list[dict]:
    """Re-run only the stage-1 sweep against the saved index and update evaluation.json."""
    tunes = load(db)
    eng = Engine.load(tunes, index)
    picks = query_tunes(tunes, per_level * len(LEVELS), seed=2026)
    jobs = [(level, picks[i * per_level + k]) for i, level in enumerate(LEVELS) for k in range(per_level)]
    sweep = stage1_sweep(tunes, eng, [j for j in jobs if j[0] == "average"])
    path = Path(out_dir) / "evaluation.json"
    res = json.loads(path.read_text(encoding="utf-8"))
    res["stage1_sweep_average_singer_perfect"] = sweep
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return sweep


def main(out_dir: str = "results", per_level: int = 200, per_length: int = 150, workers: int = 2,
         db: Path = DEFAULT_DB, index: Path = DEFAULT_INDEX, progress=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tunes = load(db)
    t0 = time.perf_counter()
    eng = Engine.build(tunes)
    build_s = time.perf_counter() - t0
    eng.save(index)
    index_mb = (Path(index) / "windows.voy").stat().st_size / 1e6
    picks = query_tunes(tunes, per_level * len(LEVELS), seed=2026)
    jobs = [(level, picks[i * per_level + k]) for i, level in enumerate(LEVELS) for k in range(per_level)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(str(db), str(index))) as pool:
        for i, r in enumerate(pool.map(_main_query, jobs, chunksize=4), start=1):
            rows.append(r)
            if progress and i % 50 == 0:
                progress(f"  {i}/{len(jobs)} hums")
        # the same tunes as the average-singer queries, so the 7-second point repeats those exact hums
        length_picks = [ti for level, ti in jobs if level == "average"][:per_length]
        ljobs = [(s, ti) for s in (3.0, 5.0, 7.0, 10.0) for ti in length_picks]
        lrows = list(pool.map(_length_query, ljobs, chunksize=4))
    progress("Storage experiment (Voyager E4M3 vs Float32)")
    storage, eng8 = storage_experiment(tunes, eng, jobs)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        eng8.save(Path(tmp))
        storage["e4m3_index_mb"] = round((Path(tmp) / "windows.voy").stat().st_size / 1e6, 1)
    storage["float32_index_mb"] = round(index_mb, 1)
    progress("Stage-1 settings sweep")
    sweep = stage1_sweep(tunes, eng, [j for j in jobs if j[0] == "average"])
    by_len = {str(s): _summ([r["rank"] for r in lrows if r["seconds"] == s]) for s in (3.0, 5.0, 7.0, 10.0)}
    result = {
        "database": {"tunes": len(tunes), "distinct_melodies": len({t.group for t in tunes}),
                     "notes": int(sum(len(t) for t in tunes)), "windows": int(eng.index.num_elements),
                     "dimensions": int(eng.index.num_dimensions), "index_build_seconds": round(build_s, 1),
                     "index_mb": round(index_mb, 1)},
        "queries_per_level": per_level,
        "hum_seconds_median": round(float(np.median([r["seconds"] for r in rows])), 2),
        "main": summarize(rows),
        "by_length_average_singer_basic_pitch": by_len,
        "storage": storage,
        "stage1_sweep_average_singer_perfect": sweep,
    }
    (out / "evaluation.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out / "queries.json").write_text(json.dumps(rows), encoding="utf-8")
    return result
