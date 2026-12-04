"""Simulated hums: a person remembering a tune, humming it, recorded on a phone.

There is no public set of hums for these tunes, so the evaluation builds one,
in three steps, with every assumption stated:

1. Remembering (`sing`). Take an excerpt of the tune (from the start 30% of
   the time, otherwise from anywhere) and give it to a singer with a skill
   level. Singers move the tune to a comfortable key, pick their own tempo,
   wobble the rhythm, mis-pitch each note slightly, drift off key over time,
   now and then sing a wrong note, leave one out or add one.
   The result is the "sung notes": what a perfect transcriber would hear.
2. Humming (`synth`). A hum-like voice: a harmonic tone with a dark spectrum
   and a nasal formant, smooth slides between notes, vibrato on long notes,
   small breaths and a dip in loudness where notes are re-attacked.
3. Recording (`record`). Spotify's Pedalboard makes it sound like a phone in a
   room: band-limiting, reverb, compression, background noise, and an MP3
   round trip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pedalboard import (Compressor, Gain, HighpassFilter, LowpassFilter, MP3Compressor, Pedalboard, PeakFilter,
                        Reverb)

SR = 22050


@dataclass(frozen=True)
class Singer:
    name: str
    detune_sd: float          # per-note pitch error, semitones
    drift_sd: float           # key drift per note (random walk), semitones
    wrong_p: float            # chance of a wrong note (1-2 semitones off)
    drop_p: float             # chance of leaving a note out
    extra_p: float            # chance of adding a passing note
    rubato_sd: float          # per-note duration wobble (log scale)


SINGERS = {
    "good": Singer("good", 0.12, 0.03, 0.02, 0.01, 0.01, 0.10),
    "average": Singer("average", 0.25, 0.06, 0.06, 0.03, 0.03, 0.18),
    "rough": Singer("rough", 0.40, 0.10, 0.12, 0.06, 0.05, 0.28),
}


@dataclass
class Hum:
    audio: np.ndarray
    sr: int
    sung_pitches: np.ndarray      # fractional MIDI pitches actually sung
    sung_seconds: np.ndarray      # their durations
    start: int                    # excerpt start (note index in the tune)
    n_notes: int                  # notes in the excerpt as written


def excerpt(pitches, beats, seconds: float, sec_per_beat: float, rng: np.random.Generator):
    """A stretch of the tune lasting about `seconds` at the chosen tempo."""
    n = len(pitches)
    dur = np.asarray(beats) * sec_per_beat
    start = 0 if rng.random() < 0.3 else int(rng.integers(0, max(1, n - 8)))
    end = start
    total = 0.0
    while end < n and total < seconds:
        total += dur[end]
        end += 1
    if total < seconds * 0.8 and start > 0:            # ran off the end: back up
        while start > 0 and total < seconds:
            start -= 1
            total += dur[start]
    return start, end


def sing(pitches, beats, singer: Singer, rng: np.random.Generator, seconds: float = 7.0):
    """What the person actually sings: (fractional MIDI pitches, durations in seconds, start, n)."""
    beats = np.asarray(beats, float)
    median_note = rng.uniform(0.25, 0.45)                      # seconds for a typical note
    spb = median_note / float(np.median(beats))
    start, end = excerpt(pitches, beats, seconds, spb, rng)
    p = np.asarray(pitches[start:end], float)
    d = beats[start:end] * spb
    p = p - np.median(p) + rng.uniform(50, 64)                 # comfortable key (D3 to E4)
    out_p, out_d = [], []
    drift = 0.0
    for x, y in zip(p, d):
        if rng.random() < singer.drop_p and len(out_p) > 0:
            continue
        drift += rng.normal(0, singer.drift_sd)
        err = rng.normal(0, singer.detune_sd)
        if rng.random() < singer.wrong_p:
            err += rng.choice([-2, -1, 1, 2])
        out_p.append(x + drift + err)
        out_d.append(y * float(np.exp(rng.normal(0, singer.rubato_sd))))
        if rng.random() < singer.extra_p:                      # a passing note squeezed in
            half = out_d[-1] / 2
            out_d[-1] = half
            out_p.append(out_p[-1] + rng.choice([-2, -1, 1, 2]))
            out_d.append(half)
    return np.array(out_p), np.maximum(np.array(out_d), 0.06), start, end - start


def synth(pitches, seconds, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """A hum-like voice following the sung notes."""
    n_samples = int(sum(seconds) * sr) + int(0.4 * sr)
    target = np.zeros(n_samples)
    amp = np.zeros(n_samples)
    t0 = int(0.15 * sr)
    for p, d in zip(pitches, seconds):
        a, b = t0, min(n_samples, t0 + int(d * sr))
        target[a:b] = p
        env = np.ones(b - a)
        att, rel = min(len(env), int(0.03 * sr)), min(len(env), int(0.05 * sr))
        env[:att] *= np.linspace(0.25, 1.0, att)                # re-attack dip
        env[len(env) - rel:] *= np.linspace(1.0, 0.35, rel)
        if rng.random() < 0.08:                                  # a breath
            env[-min(len(env), int(0.08 * sr)):] = 0.0
        amp[a:b] = env * 10 ** (rng.normal(0, 3) / 20)
        t0 = b
    # glide between notes: hold pitch through silences, then smooth (~40 ms one-pole filter)
    from scipy.signal import lfilter
    nz = np.where(target > 0, np.arange(n_samples), 0)
    target = target[np.maximum.accumulate(nz)]
    target[target == 0] = target[target > 0][0] if np.any(target > 0) else 60.0
    alpha = 1 - np.exp(-1 / (0.04 * sr))
    midi, _ = lfilter([alpha], [1, alpha - 1], target, zi=[(1 - alpha) * target[0]])
    t = np.arange(n_samples) / sr
    vib = rng.uniform(0.08, 0.25) * np.sin(2 * np.pi * rng.uniform(4.8, 6.2) * t)
    midi = midi + vib + np.cumsum(rng.normal(0, 0.002, n_samples))
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    y = np.zeros(n_samples)
    for k in range(1, 25):
        y += np.where(k * f0 < sr / 2 - 500, k ** -1.6 * np.sin(k * phase), 0.0)
    y *= np.convolve(amp, np.ones(int(0.005 * sr)) / int(0.005 * sr), mode="same")
    y += 0.003 * rng.standard_normal(n_samples) * (amp > 0)        # breathiness
    voice = Pedalboard([PeakFilter(cutoff_frequency_hz=rng.uniform(250, 350), gain_db=6, q=1.0),
                        PeakFilter(cutoff_frequency_hz=2500, gain_db=-8, q=0.8),
                        LowpassFilter(cutoff_frequency_hz=4000)])
    y = voice(y.astype(np.float32), sr)
    return y / (np.max(np.abs(y)) + 1e-9) * 0.5


def record(audio: np.ndarray, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Phone in a room: band-limit, reverb, compression, noise, MP3."""
    room = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=float(rng.uniform(80, 200))),
        LowpassFilter(cutoff_frequency_hz=float(rng.uniform(3500, 8000))),
        Reverb(room_size=float(rng.uniform(0.05, 0.5)), wet_level=float(rng.uniform(0.05, 0.3)), dry_level=0.8),
        Compressor(threshold_db=-18, ratio=3, attack_ms=5, release_ms=80),
    ])
    y = room(audio.astype(np.float32), sr)
    noise = np.cumsum(rng.standard_normal(len(y))) * 0.02                 # brown-ish room noise
    noise = (noise - np.convolve(noise, np.ones(2000) / 2000, mode="same")) + 0.3 * rng.standard_normal(len(y))
    snr_db = rng.uniform(10, 30)
    noise *= np.sqrt(np.mean(y ** 2) / (np.mean(noise ** 2) + 1e-12) / 10 ** (snr_db / 10))
    y = (y + noise).astype(np.float32)
    y = Pedalboard([MP3Compressor(vbr_quality=float(rng.uniform(2, 7))), Gain(gain_db=0.0)])(y, sr)
    return (y / (np.max(np.abs(y)) + 1e-9) * 0.9).astype(np.float32)


def hum(pitches, beats, singer: Singer, seed: int, seconds: float = 7.0) -> Hum:
    rng = np.random.default_rng(seed)
    p, d, start, n = sing(pitches, beats, singer, rng, seconds)
    audio = record(synth(p, d, rng), rng)
    return Hum(audio, SR, p, d, start, n)
