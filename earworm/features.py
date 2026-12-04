"""Turning note sequences into things that can be compared, whatever the key and tempo.

People hum in whatever key is comfortable and at whatever speed they remember,
and transcription splits or merges held notes. So every representation here is:

* transposition-invariant: pitch is used only relative to the window's own
  median, or as intervals between notes;
* tempo-invariant: durations are used only relative to the window's length,
  or as ratios between consecutive notes;
* blind to repeated notes: consecutive notes at the same pitch are merged
  first ("collapsing"), because whether a held note was sung as one note or
  three is the least reliable part of a hum.
"""

from __future__ import annotations

import numpy as np

WINDOW = 8          # notes per window (after collapsing)
CONTOUR_POINTS = 16
INTERVAL_CLIP = 7.0


def collapse(pitches, durations, tol: float = 0.5):
    """Merge consecutive notes within `tol` semitones of each other, adding their durations."""
    p = np.asarray(pitches, dtype=float)
    d = np.asarray(durations, dtype=float)
    if len(p) == 0:
        return p, d
    keep_p, keep_d = [p[0]], [d[0]]
    for x, y in zip(p[1:], d[1:]):
        if abs(x - keep_p[-1]) < tol:
            keep_d[-1] += y
        else:
            keep_p.append(x)
            keep_d.append(y)
    return np.array(keep_p), np.array(keep_d)


def window_vector(p: np.ndarray, d: np.ndarray) -> np.ndarray:
    """One window -> fixed-length vector: pitch contour over normalised time, plus intervals.

    The contour samples the melody at CONTOUR_POINTS evenly spaced moments of
    the window (so tempo cancels) and subtracts the median pitch (so key
    cancels). The intervals carry the same information without timing, which
    helps when the hummer's rhythm is off.
    """
    t = np.concatenate([[0.0], np.cumsum(d)])
    t = t / t[-1]
    at = (np.arange(CONTOUR_POINTS) + 0.5) / CONTOUR_POINTS
    idx = np.clip(np.searchsorted(t, at, side="right") - 1, 0, len(p) - 1)
    contour = p[idx] - np.median(p)
    intervals = np.clip(np.diff(p), -INTERVAL_CLIP, INTERVAL_CLIP)
    return np.concatenate([contour * 0.5, intervals]).astype(np.float32)


def windows(pitches, durations, hop: int = 1, collapsed: bool = False):
    """All windows of WINDOW collapsed notes. Returns (vectors (n, dim), start positions)."""
    p, d = (np.asarray(pitches, float), np.asarray(durations, float)) if collapsed else collapse(pitches, durations)
    if len(p) < WINDOW:
        return np.zeros((0, CONTOUR_POINTS + WINDOW - 1), np.float32), np.zeros(0, int)
    starts = np.arange(0, len(p) - WINDOW + 1, hop)
    return np.stack([window_vector(p[s:s + WINDOW], d[s:s + WINDOW]) for s in starts]), starts


def align_features(pitches, durations, collapsed: bool = False):
    """(intervals, log duration ratios) between consecutive collapsed notes."""
    p, d = (np.asarray(pitches, float), np.asarray(durations, float)) if collapsed else collapse(pitches, durations)
    d = np.maximum(d, 1e-3)
    return np.diff(p), np.diff(np.log(d))
