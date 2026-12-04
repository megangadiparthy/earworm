"""Audio -> a sequence of notes (pitch, duration in seconds).

basic_pitch(): Spotify's Basic Pitch (Bittner et al., ICASSP 2022), a small
    neural network that transcribes audio to notes, run through ONNX Runtime.
    It is built for any instrument and for chords, so its output is reduced to
    one melody line: overlapping notes keep the louder one, very short or
    faint notes are dropped, short notes pitched between their neighbours are
    treated as the voice gliding (not notes), and an isolated note an octave
    away from both neighbours is folded back (a classic octave error).

pyin(): the baseline, the pYIN pitch tracker (Mauch and Dixon, 2014) in
    librosa, with a simple segmentation: a new note starts when the pitch
    moves more than 0.75 semitone from the current note's median, or after a
    gap.
"""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache

import numpy as np

MIN_NOTE_S = 0.07
GLIDE_S = 0.15


@lru_cache(maxsize=1)
def _model():
    import logging
    logging.getLogger().setLevel(logging.ERROR)
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model
    return Model(ICASSP_2022_MODEL_PATH)


def basic_pitch(audio: np.ndarray, sr: int):
    """Basic Pitch transcription reduced to a single melody line."""
    import contextlib
    import io

    import soundfile as sf
    from basic_pitch.inference import predict

    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sf.write(path, audio, sr)
        # Thresholds tuned on a separate pilot set of 80 hums (not the evaluation set): the
        # defaults (onset 0.5, 80 ms) split held notes; onset 0.7 and 120 ms took top-1 on
        # good singers from 50% to 72% there.
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, events = predict(path, _model(), onset_threshold=0.7, frame_threshold=0.3,
                                   minimum_note_length=120, minimum_frequency=60.0, maximum_frequency=1000.0,
                                   multiple_pitch_bends=False, melodia_trick=True)
    finally:
        os.remove(path)
    # Basic Pitch rounds each note to a semitone but also reports pitch bends (in thirds of a
    # semitone) from its contour output. Hums drift off the piano grid, so the bends matter:
    # on simulated average-singer hums they cut the median pitch error from 0.32 to 0.22 semitones.
    notes = []
    for s, e, p, a, *rest in events:
        bends = rest[0] if rest and rest[0] is not None and len(rest[0]) else [0]
        notes.append((float(s), float(e), float(p) + float(np.mean(bends)) / 3.0, float(a)))
    return monophonic(notes)


def monophonic(events):
    """Reduce (start, end, pitch, amplitude) note events to one line of notes."""
    if not events:
        return np.zeros(0), np.zeros(0)
    events = sorted(events, key=lambda e: e[0])
    loudest = max(a for *_, a in events)
    events = [e for e in events if e[3] >= 0.25 * loudest and e[1] - e[0] >= MIN_NOTE_S]
    line: list[list[float]] = []
    for s, e, p, a in events:
        if line and s < line[-1][1]:
            ps, pe, pp, pa = line[-1]
            overlap = min(e, pe) - s
            if overlap > 0.5 * min(e - s, pe - ps):          # competing notes: keep the stronger
                if a * (e - s) > pa * (pe - ps):
                    line[-1] = [s, e, p, a]
                continue
            line[-1][1] = s                                   # slight overlap: trim
        line.append([s, e, p, a])
    # glides: a short note whose pitch lies strictly between its neighbours is the
    # voice sliding from one note to the next, not a note; give its time to the previous note
    changed = True
    while changed and len(line) > 2:
        changed = False
        for i in range(1, len(line) - 1):
            a, b, c = line[i - 1][2], line[i][2], line[i + 1][2]
            if line[i][1] - line[i][0] < GLIDE_S and min(a, c) < b < max(a, c):
                line[i - 1][1] = line[i][1]
                del line[i]
                changed = True
                break
    pitches = np.array([x[2] for x in line], dtype=float)
    for i in range(1, len(pitches) - 1):                       # octave slips
        for shift in (12, -12):
            if abs(pitches[i] - shift - pitches[i - 1]) <= 4 and abs(pitches[i] - shift - pitches[i + 1]) <= 4 \
                    and abs(pitches[i - 1] - pitches[i + 1]) <= 4:
                pitches[i] -= shift
    starts = np.array([x[0] for x in line])
    ends = np.array([x[1] for x in line])
    durations = np.diff(np.append(starts, ends[-1]))            # inter-onset intervals
    return pitches, np.maximum(durations, MIN_NOTE_S)


def pyin(audio: np.ndarray, sr: int, hop: int = 256):
    """pYIN pitch track segmented into notes."""
    import librosa

    f0, voiced, _ = librosa.pyin(audio.astype(float), fmin=65.0, fmax=1000.0, sr=sr, frame_length=2048,
                                 hop_length=hop)
    midi = librosa.hz_to_midi(np.where(voiced, f0, np.nan))
    dt = hop / sr
    notes: list[tuple[float, float]] = []      # (pitch, seconds)
    cur: list[float] = []
    gap = 0
    pending = 0
    for m in midi:
        if np.isnan(m):
            gap += 1
            if gap * dt > 0.05 and cur:
                notes.append((float(np.median(cur)), len(cur) * dt))
                cur = []
            continue
        gap = 0
        if cur and abs(m - np.median(cur)) > 0.75:
            pending += 1
            if pending >= 3:                    # sustained move: a new note
                notes.append((float(np.median(cur)), len(cur) * dt))
                cur = [m]
                pending = 0
            continue
        pending = 0
        cur.append(m)
    if cur:
        notes.append((float(np.median(cur)), len(cur) * dt))
    notes = [n for n in notes if n[1] >= MIN_NOTE_S]
    if not notes:
        return np.zeros(0), np.zeros(0)
    return np.array([n[0] for n in notes]), np.array([n[1] for n in notes])
