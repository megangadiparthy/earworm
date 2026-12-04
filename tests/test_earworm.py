import numpy as np
import pytest

from earworm.align import align_many, local_align, pad
from earworm.corpus import Tune, _group
from earworm.features import align_features, collapse, window_vector, windows
from earworm.hum import SINGERS, hum, record, sing, synth
from earworm.search import Engine
from earworm.transcribe import monophonic

MELODY = np.array([67, 69, 70, 72, 74, 76, 77, 79, 74, 70, 67, 69, 70, 72, 74, 72, 70, 69, 67, 67])
BEATS = np.array([.75, .25, .25, .25, .25, .25, 1, .5, .25, .25, .5, .5, .5, .5, 1, .5, .5, .5, 1, 1])


# --- features: key and tempo must not matter -------------------------------------

def test_collapse_merges_repeated_notes():
    p, d = collapse([60, 60, 62, 62.2, 64], [1, 1, 1, 1, 2])
    assert p.tolist() == [60, 62, 64] and d.tolist() == [2, 2, 2]


def test_window_vector_ignores_key_and_tempo():
    p, d = collapse(MELODY[:12], BEATS[:12])
    v = window_vector(p[:8], d[:8])
    assert np.allclose(v, window_vector(p[:8] + 5, d[:8]))          # transposed up a fourth
    assert np.allclose(v, window_vector(p[:8], d[:8] * 2.5))        # much slower
    assert not np.allclose(v, window_vector(p[1:9], d[1:9]))


def test_windows_skip_melodies_that_are_too_short():
    v, s = windows([60, 62, 64], [1, 1, 1])
    assert v.shape[0] == 0 and len(s) == 0


# --- alignment ----------------------------------------------------------------------

def _feats(p, d):
    return align_features(p, d)


def test_alignment_ignores_key_and_tempo_and_finds_excerpts():
    tq, td = _feats(MELODY, BEATS)
    q_int, q_dur = _feats(MELODY[4:14] + 3, BEATS[4:14] * 1.7)      # excerpt, new key, slower
    other = np.random.default_rng(0).integers(60, 72, 20)
    o_int, o_dur = _feats(other, np.ones(20))
    s = local_align(q_int, q_dur, pad([tq, o_int]), pad([td, o_dur]))
    assert s[0] > 1.3 and s[0] > 2 * s[1]


def test_a_wrong_note_costs_a_little():
    tq, td = _feats(MELODY, BEATS)
    clean = _feats(MELODY[2:16], BEATS[2:16])
    wrong = MELODY[2:16].copy()
    wrong[6] += 2
    noisy = _feats(wrong, BEATS[2:16])
    s_clean = local_align(*clean, pad([tq]), pad([td]))[0]
    s_wrong = local_align(*noisy, pad([tq]), pad([td]))[0]
    assert s_clean > s_wrong > 0.6


def test_batched_alignment_matches_one_at_a_time():
    rng = np.random.default_rng(1)
    cands = [rng.integers(55, 80, rng.integers(10, 60)) for _ in range(30)]
    feats = [_feats(c, rng.uniform(0.25, 1, len(c))) for c in cands]
    q = _feats(cands[7][3:15], np.ones(12))
    batched = align_many(*q, [f[0] for f in feats], [f[1] for f in feats], batch=7)
    single = [local_align(*q, pad([f[0]]), pad([f[1]]))[0] for f in feats]
    assert np.allclose(batched, single)


# --- the database and search -------------------------------------------------------

def _toy_db(n=200, seed=2):
    rng = np.random.default_rng(seed)
    tunes = []
    for i in range(n):
        steps = rng.choice([-4, -3, -2, -1, 1, 2, 3, 5], size=50)
        p, x = [], 62
        for s in steps:                       # a random walk that bounces off the range limits
            x = x + s if 48 <= x + s <= 84 else x - s
            p.append(x)
        p = np.array(p, dtype=np.int16)
        b = rng.choice([0.5, 1.0, 1.5, 2.0], size=50).astype(np.float32)
        tunes.append(Tune(f"toy/{i}", f"Toy {i}", "toy", p, b))
    tunes.append(Tune("toy/dup", "Toy 0 again", "toy", tunes[0].pitches + 2, tunes[0].beats))   # transposed copy
    _group(tunes)
    return tunes


def test_transposed_duplicates_share_a_group():
    tunes = _toy_db()
    assert tunes[-1].group == tunes[0].group and tunes[1].group != tunes[0].group


def test_two_stage_search_finds_excerpts_like_exhaustive_search():
    tunes = _toy_db()
    eng = Engine.build(tunes)
    rng = np.random.default_rng(3)
    for k in rng.choice(len(tunes) - 1, 15, replace=False):
        t = tunes[k]
        s = int(rng.integers(0, 30))
        q_p = t.pitches[s:s + 14] - 4 + rng.normal(0, 0.15, 14)
        q_d = t.beats[s:s + 14] * 0.4
        two = eng.search(q_p, q_d, top=3)
        full = eng.search(q_p, q_d, top=3, exhaustive=True)
        assert tunes[two.hits[0].tune].group == t.group
        assert tunes[full.hits[0].tune].group == t.group


def test_no_melody_means_no_answer():
    eng = Engine.build(_toy_db(40))
    assert eng.search(np.full(10, 60.0), np.ones(10)).hits == []          # one held note


def test_engine_round_trips_through_disk(tmp_path):
    tunes = _toy_db(60)
    eng = Engine.build(tunes)
    eng.save(tmp_path)
    again = Engine.load(tunes, tmp_path)
    q = (tunes[5].pitches[:12], tunes[5].beats[:12])
    assert [h.tune for h in eng.search(*q).hits] == [h.tune for h in again.search(*q).hits]


# --- transcription post-processing ----------------------------------------------------

def test_monophonic_keeps_the_stronger_note_and_drops_glides_and_octave_slips():
    events = [
        (0.0, 0.5, 60, 0.9),
        (0.05, 0.45, 72, 0.3),           # weak overlapping harmonic -> dropped by loudness
        (0.5, 0.6, 62, 0.8),             # short and between 60 and 64 -> a glide
        (0.6, 1.1, 64, 0.9),
        (1.1, 1.5, 77, 0.9),             # an octave above both neighbours -> folded to 65
        (1.5, 2.0, 66, 0.9),
    ]
    p, d = monophonic(events)
    assert p.tolist() == [60, 64, 65, 66]
    assert d[0] == pytest.approx(0.6)


# --- the hum simulator ------------------------------------------------------------

def test_sing_is_reproducible_and_stays_in_a_voice_range():
    a = sing(MELODY, BEATS, SINGERS["average"], np.random.default_rng(5))
    b = sing(MELODY, BEATS, SINGERS["average"], np.random.default_rng(5))
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])
    assert 40 < np.median(a[0]) < 70 and np.all(a[1] > 0)


def test_hum_audio_is_finite_and_about_the_right_length():
    h = hum(MELODY, BEATS, SINGERS["good"], seed=4, seconds=5)
    assert np.all(np.isfinite(h.audio)) and np.max(np.abs(h.audio)) <= 1.0
    assert abs(len(h.audio) / h.sr - (h.sung_seconds.sum() + 0.55)) < 0.6
    y = synth(np.array([60.0, 64.0]), np.array([0.5, 0.5]), np.random.default_rng(0))
    assert len(record(y, np.random.default_rng(0))) == len(y)


@pytest.mark.slow
def test_basic_pitch_hears_a_clean_hum():
    from earworm.transcribe import basic_pitch
    rng = np.random.default_rng(0)
    sung = np.array([60.0, 62, 64, 65, 67, 65, 64, 62, 60])
    audio = synth(sung, np.full(len(sung), 0.4), rng)
    p, _ = basic_pitch(audio, 22050)
    p, _ = collapse(p, np.ones(len(p)))
    assert np.allclose(np.round(np.diff(p)), np.diff(sung))
