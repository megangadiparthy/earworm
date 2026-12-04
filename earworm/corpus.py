"""The melody database: public-domain tunes from music21's bundled corpus.

Collections used (all in the public domain, shipped inside the music21
package, so nothing is downloaded):

  essenFolksong   German and Chinese folk songs (Essen Folksong Collection)
  oneills1850     O'Neill's Music of Ireland (1903): 1,850 Irish tunes
  airdsAirs       Aird's Selection of Scotch, English, Irish and Foreign Airs (1780s)
  ryansMammoth    Ryan's Mammoth Collection (1883): American fiddle tunes
  miscFolk        assorted folk tunes

Each tune becomes a monophonic note sequence: MIDI pitch and duration in
beats. Chords keep their top note, tied notes are merged, grace notes are
dropped. Repeats are not expanded: a hum is matched against the melody as
written.

Some tunes appear in more than one collection, or twice in one. Tunes whose
melodies are identical up to transposition share a `group`, and a search
counts as correct if it returns any tune in the right group.
"""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COLLECTIONS = ("essenFolksong", "oneills1850", "airdsAirs", "ryansMammoth", "miscFolk")
MIN_NOTES = 12
DEFAULT_DB = Path.home() / ".cache" / "earworm" / "melodies.json.gz"


@dataclass
class Tune:
    id: str
    title: str
    collection: str
    pitches: np.ndarray       # MIDI note numbers
    beats: np.ndarray         # durations in quarter notes
    group: int = -1

    def __len__(self) -> int:
        return len(self.pitches)


def _extract(score) -> tuple[list[int], list[float]]:
    from music21 import chord, note

    pitches: list[int] = []
    beats: list[float] = []
    tied = False
    for n in score.flatten().notes:
        ql = float(n.quarterLength)
        if ql <= 0:                                   # grace note
            continue
        if isinstance(n, chord.Chord):
            p = max(x.midi for x in n.pitches)
        elif isinstance(n, note.Note):
            p = n.pitch.midi
        else:
            continue
        if tied and pitches and pitches[-1] == p:
            beats[-1] += ql                           # continuation of a tie
        else:
            pitches.append(p)
            beats.append(ql)
        tied = n.tie is not None and n.tie.type in ("start", "continue")
    return pitches, beats


def parse_file(path: str) -> list[dict]:
    """All tunes in one ABC file (a file can hold hundreds)."""
    from music21 import converter

    p = Path(path)
    collection = p.parent.name
    try:
        obj = converter.parse(p, format="abc")
    except Exception:                                  # a few files have ABC the parser rejects
        return []
    scores = list(obj.scores) if hasattr(obj, "scores") else [obj]
    out = []
    for k, s in enumerate(scores):
        try:
            pitches, beats = _extract(s)
        except Exception:
            continue
        if len(pitches) < MIN_NOTES:
            continue
        md = s.metadata
        title = (md.title if md is not None and md.title else None) or f"{p.stem} #{k + 1}"
        number = md.number if md is not None and md.number else k + 1
        out.append({"id": f"{collection}/{p.stem}/{number}", "title": title.strip(), "collection": collection,
                    "pitches": pitches, "beats": [round(b, 4) for b in beats]})
    return out


def _group(tunes: list[Tune]) -> None:
    """Tunes with the same interval sequence (any transposition) share a group."""
    seen: dict[tuple, int] = {}
    for t in tunes:
        key = tuple(np.diff(t.pitches).tolist())
        t.group = seen.setdefault(key, len(seen))


def build(out: Path = DEFAULT_DB, workers: int = 2, progress=print) -> list[Tune]:
    from music21 import corpus

    paths = [str(p) for p in corpus.getPaths(fileExtensions=("abc",)) if p.parent.name in COLLECTIONS]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, part in enumerate(pool.map(parse_file, sorted(paths), chunksize=4), start=1):
            rows.extend(part)
            if progress and i % 200 == 0:
                progress(f"  parsed {i}/{len(paths)} files, {len(rows)} tunes")
    # ids must be unique: a few files reuse X: numbers
    seen: dict[str, int] = {}
    for r in rows:
        n = seen.get(r["id"], 0)
        seen[r["id"]] = n + 1
        if n:
            r["id"] = f"{r['id']}~{n}"
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        json.dump(rows, fh)
    return load(out)


def load(path: Path = DEFAULT_DB) -> list[Tune]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = json.load(fh)
    tunes = [Tune(r["id"], r["title"], r["collection"], np.array(r["pitches"], dtype=np.int16),
                  np.array(r["beats"], dtype=np.float32)) for r in rows]
    _group(tunes)
    return tunes


def load_or_build(path: Path = DEFAULT_DB, workers: int = 2, progress=print) -> list[Tune]:
    path = Path(path)
    if path.exists():
        return load(path)
    if progress:
        progress(f"Building the melody database at {path} (one time, a few minutes)...")
    return build(path, workers=workers, progress=progress)
