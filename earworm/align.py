"""Stage 2: local alignment of the hum against candidate melodies.

Smith-Waterman alignment on (interval, log duration ratio) pairs, so a hum of
any part of a tune, in any key and at any tempo, can match, and a wrong,
missing or extra note costs a little instead of breaking the match.

Per aligned pair of notes:
    interval score  1 - min(|dq - dt|, 2)     exact = 1, one semitone off = 0, two or more = -1
    rhythm score    1 - 2 min(|rq - rt|, 1)   same duration ratio = 1, very different = -1
    pair score      interval + RHYTHM_WEIGHT * rhythm
A gap (a note in one sequence and not the other) costs GAP.

It runs on many candidates at once: the recurrence is vectorised over
candidates, and the within-row dependency H[j] = max(cur[j], H[j-1] - GAP) is a
running maximum, computed with np.maximum.accumulate.
"""

from __future__ import annotations

import numpy as np

RHYTHM_WEIGHT = 0.4
GAP = 1.0


def pad(seqs: list[np.ndarray], fill=np.nan) -> np.ndarray:
    n = max((len(s) for s in seqs), default=0)
    out = np.full((len(seqs), max(n, 1)), fill, dtype=np.float64)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out


def local_align(q_int: np.ndarray, q_dur: np.ndarray, t_int: np.ndarray, t_dur: np.ndarray,
                gap: float = GAP, rhythm_weight: float = RHYTHM_WEIGHT) -> np.ndarray:
    """Best local alignment score of one query against each row of (t_int, t_dur).

    t_int, t_dur: (candidates, length) arrays, NaN-padded. Returns (candidates,)
    scores divided by the query length, so roughly 0 (no match) to 1.4 (perfect).
    """
    c, length = t_int.shape
    n = len(q_int)
    if n == 0 or length == 0:
        return np.zeros(c)
    valid = ~np.isnan(t_int)
    ramp = gap * np.arange(length)
    prev = np.zeros((c, length + 1))
    best = np.zeros(c)
    for i in range(n):
        s_int = 1.0 - np.minimum(np.abs(q_int[i] - t_int), 2.0)
        s_dur = 1.0 - 2.0 * np.minimum(np.abs(q_dur[i] - t_dur), 1.0)
        s = np.where(valid, s_int + rhythm_weight * s_dur, -np.inf)
        cur = np.maximum(0.0, np.maximum(prev[:, :-1] + s, prev[:, 1:] - gap))
        cur = np.where(valid, cur, 0.0)
        h = np.maximum.accumulate(cur + ramp, axis=1) - ramp
        h = np.where(valid, h, 0.0)
        best = np.maximum(best, h.max(axis=1))
        prev = np.concatenate([np.zeros((c, 1)), h], axis=1)
    return best / n


def align_many(q_int, q_dur, cand_int: list[np.ndarray], cand_dur: list[np.ndarray], batch: int = 1500) -> np.ndarray:
    """local_align over a list of candidates, in batches of similar length to limit padding."""
    order = np.argsort([len(x) for x in cand_int])
    scores = np.zeros(len(cand_int))
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        scores[idx] = local_align(q_int, q_dur, pad([cand_int[i] for i in idx]), pad([cand_dur[i] for i in idx]))
    return scores
