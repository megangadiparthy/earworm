"""earworm: hum it, find it.

  earworm build                      build the melody database and search index (one time)
  earworm search my_hum.wav          find the tune you hummed
  earworm demo "Enchanted Valley"    simulate a hum of a tune, save it, and search for it
  earworm evaluate                   reproduce the README tables
  earworm figures                    redraw the README figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def note_name(midi: float) -> str:
    m = int(round(midi))
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def _engine(progress=print):
    from .corpus import load_or_build
    from .search import Engine
    tunes = load_or_build(progress=progress)
    return tunes, Engine.load_or_build(tunes, progress=progress)


def _transcribe(audio, sr, method):
    from .transcribe import basic_pitch, pyin
    return basic_pitch(audio, sr) if method == "basic_pitch" else pyin(audio, sr)


def _show(tunes, result, transcribed, top):
    p, d = transcribed
    print(f"Heard {len(p)} notes: " + " ".join(note_name(x) for x in p[:24]) + (" ..." if len(p) > 24 else ""))
    print(f"Searched {len(tunes):,} tunes in {result.stage1_ms + result.stage2_ms:.0f} ms "
          f"({result.candidates} candidates from Voyager, then alignment).\n")
    if not result.hits:
        print("No match. Try humming a little longer (5 to 10 seconds works best).")
        return
    for i, h in enumerate(result.hits[:top], start=1):
        t = tunes[h.tune]
        print(f"{i:>2}. {t.title}  [{t.collection}]  score {h.score:.2f}")


def cmd_build(a) -> int:
    tunes, eng = _engine()
    print(f"{len(tunes):,} tunes, {eng.index.num_elements:,} indexed windows. Ready.")
    return 0


def cmd_search(a) -> int:
    import librosa
    tunes, eng = _engine()
    audio, sr = librosa.load(a.audio, sr=22050, mono=True)
    notes = _transcribe(audio, sr, a.transcriber)
    _show(tunes, eng.search(*notes, top=a.top), notes, a.top)
    return 0


def cmd_demo(a) -> int:
    import soundfile as sf

    from .hum import SINGERS, hum
    tunes, eng = _engine()
    matches = [i for i, t in enumerate(tunes) if a.title.lower() in t.title.lower()]
    if not matches:
        print(f"No tune titled like '{a.title}'. Try: " + ", ".join(t.title for t in tunes[:5]))
        return 1
    t = tunes[matches[0]]
    h = hum(t.pitches, t.beats, SINGERS[a.singer], seed=a.seed)
    sf.write(a.out, h.audio, h.sr)
    print(f"Simulated an {a.singer} singer humming '{t.title}' for {len(h.audio) / h.sr:.1f} s -> {a.out}\n")
    notes = _transcribe(h.audio, h.sr, a.transcriber)
    res = eng.search(*notes, top=a.top)
    _show(tunes, res, notes, a.top)
    rank = next((i for i, x in enumerate(res.hits, 1) if tunes[x.tune].group == t.group), None)
    print(f"\nThe right tune came {'#' + str(rank) if rank else 'outside the top ' + str(a.top)}.")
    return 0


def cmd_evaluate(a) -> int:
    from .evaluate import main as evaluate
    res = evaluate(a.out, per_level=a.per_level, workers=a.workers)
    print(json.dumps(res["main"], indent=1))
    return 0


def cmd_figures(a) -> int:
    from .report import figures
    res = json.loads((Path(a.results) / "evaluation.json").read_text(encoding="utf-8"))
    for p in figures(res, a.out):
        print(f"Wrote {p}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="earworm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build", help="build the melody database and index (one time)")
    s.set_defaults(fn=cmd_build)
    s = sub.add_parser("search", help="find the tune in a recording of humming")
    s.add_argument("audio")
    s.add_argument("--transcriber", choices=["basic_pitch", "pyin"], default="basic_pitch")
    s.add_argument("--top", type=int, default=5)
    s.set_defaults(fn=cmd_search)
    s = sub.add_parser("demo", help="simulate a hum of a tune and search for it")
    s.add_argument("title")
    s.add_argument("--singer", choices=["good", "average", "rough"], default="average")
    s.add_argument("--transcriber", choices=["basic_pitch", "pyin"], default="basic_pitch")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", default="hum.wav")
    s.add_argument("--top", type=int, default=5)
    s.set_defaults(fn=cmd_demo)
    s = sub.add_parser("evaluate", help="reproduce the README tables (about 20 minutes on 2 cores)")
    s.add_argument("--out", default="results")
    s.add_argument("--per-level", type=int, default=200)
    s.add_argument("--workers", type=int, default=2)
    s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("figures", help="redraw docs/*.png from results/evaluation.json")
    s.add_argument("--results", default="results")
    s.add_argument("--out", default="docs")
    s.set_defaults(fn=cmd_figures)
    a = p.parse_args(argv)
    np.set_printoptions(suppress=True)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
