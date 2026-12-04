# Earworm

**Hum it, find it: query-by-humming over 12,937 public-domain tunes, built on three of Spotify's open-source projects.**

You hum a few seconds of a tune into your phone. Earworm turns the hum into notes with [Basic Pitch](https://github.com/spotify/basic-pitch), narrows thirteen thousand melodies to a few hundred candidates with a [Voyager](https://github.com/spotify/voyager) nearest-neighbour index, and re-ranks those with a melody alignment that doesn't care what key you hum in, how fast you go, or a note you got wrong. To test it on hundreds of hums, it simulates singers of three skill levels and records them through a phone-in-a-room chain built with [Pedalboard](https://github.com/spotify/pedalboard).

```
hum.wav ──► Basic Pitch ──► notes ──► Voyager window search ──► 300 candidates ──► alignment ──► ranked tunes
            (≈155 ms)                  (≈3 ms)                                     (≈30 ms)
```

![Share of hums where the right tune is ranked first and in the top 10, by singer skill and transcriber](docs/accuracy.png)

*600 simulated hums of about 7.5 seconds, each of a different tune, none used while tuning. Bars are the two-stage search; whiskers are 95% Wilson intervals.*

## Results

Right tune ranked first / in the top 10, two-stage search, 200 hums per singer level:

| Transcription | Good singer | Average singer | Rough singer |
|---|---|---|---|
| Perfect transcription (ceiling) | 88% / 96% | 69% / 78% | 32% / 42% |
| **Basic Pitch** (Spotify) | 70% / 79% | 44% / 55% | 14% / 22% |
| pYIN (baseline) | 74% / 84% | 48% / 61% | 17% / 27% |

"Perfect transcription" searches with the notes the simulated singer actually sang, so it separates search errors from transcription errors. A search counts as correct if it returns any copy of the right melody (some tunes appear in several collections).

**What the numbers say**

- **Singing matters most.** Even with perfect transcription, the right tune comes first for 88% of good singers and 32% of rough ones. Rough singers' wrong notes and drifting key compound over seven seconds, and folk tunes are built from the same scale fragments, so many tunes are a near match.
- **Transcription costs 18 to 26 points.** Going from the sung notes to Basic Pitch's notes lowers top-1 accuracy by 18 to 26 points at every skill level.
- **The baseline beat Spotify's model on these hums.** Across all 600 hums, pYIN ranked the right tune first 3.8 points more often than Basic Pitch (95% CI +0.3 to +7.5, paired bootstrap) and in the top 10 5.7 points more often (+2.0 to +9.3). Basic Pitch was faster (155 ms vs 250 ms per hum). The simulated voice is one clean harmonic tone, which is exactly what pYIN, a single-voice pitch tracker, is built for; Basic Pitch is built for any instrument and for chords. Real voices, with breath, changing vowels and a room, are the test that would settle it (see Limitations).
- **Basic Pitch needed help to get here.** It rounds every note to a piano key, and people don't sing on piano keys. Averaging the pitch-bend output the model already produces into each note cut the median pitch error on simulated hums from 0.32 to 0.22 semitones, and raising the onset threshold to 0.7 and the minimum note length to 120 ms stopped it splitting held notes, which took good-singer top-1 from 50% to 72% on the pilot hums. The 97 pilot tunes used for tuning are excluded from every number here.

## Speed: two stages instead of aligning against everything

Aligning a hum against every tune is accurate but takes about 0.4 seconds. The two-stage search takes about 30 ms and gives up a little accuracy:

| Transcription | Singer | Two-stage: first / top 10 | Every tune: first / top 10 | Stage 1 keeps the right tune | Search, median |
|---|---|---|---|---|---|
| Perfect | good | 88% / 96% | 92% / 98% | 96% | 33 ms vs 387 ms |
| Perfect | average | 69% / 78% | 70% / 86% | 78% | 31 ms vs 416 ms |
| Perfect | rough | 32% / 42% | 32% / 47% | 50% | 34 ms vs 445 ms |
| Basic Pitch | good | 70% / 79% | 72% / 88% | 80% | 27 ms vs 376 ms |
| Basic Pitch | average | 44% / 55% | 48% / 65% | 62% | 32 ms vs 388 ms |
| Basic Pitch | rough | 14% / 22% | 14% / 25% | 40% | 27 ms vs 386 ms |
| pYIN | good | 74% / 84% | 80% / 92% | 86% | 29 ms vs 376 ms |
| pYIN | average | 48% / 61% | 52% / 70% | 64% | 33 ms vs 416 ms |
| pYIN | rough | 17% / 27% | 14% / 28% | 42% | 29 ms vs 398 ms |

Across all 1,800 searches, the two-stage search is about 13 times faster (median 31 ms vs 396 ms) and gives up about 2 points of top-1 and 6 points of top-10 accuracy. The loss is almost all in stage 1: when Voyager's candidates include the right tune, alignment usually puts it near the top. The 95th-percentile two-stage search time is 73 to 91 ms.

![Top-10 accuracy against search time for different numbers of candidates](docs/speed.png)

Re-ranking more candidates buys accuracy at a steep price in time (average singers, perfect transcription; labels are the median number of tunes actually re-ranked). The default, 300 candidates, sits at the knee: 78% in the top 10 in 35 ms, against 86% in 392 ms for every tune.

**Voyager's 8-bit storage.** Storing the index as E4M3 (8-bit floats) instead of 32-bit floats changed accuracy by less than a point (63.3% → 62.8% top-1 across 600 hums of perfectly transcribed notes) and shrank the index from 83 MB to 59 MB. It shrinks less than 4× because at 23 dimensions the graph's links, not the vectors, take most of the space.

## How long to hum

![Accuracy against hum length for an average singer through Basic Pitch](docs/length.png)

The same 150 tunes hummed by an average singer for 3, 5, 7 and 10 seconds, through Basic Pitch. Three seconds is rarely enough (17% ranked first); ten seconds gets to 61%. The app should ask for "about ten seconds", not "a few".

## How it works

**The melodies** (`corpus.py`). 12,937 traditional tunes (12,515 distinct melodies, 910,295 notes) from the public-domain collections bundled inside [music21](https://github.com/cuthbertLab/music21): the Essen Folksong Collection (German and Chinese folk songs), O'Neill's *Music of Ireland* (1903), Aird's *Airs* (1780s), Ryan's *Mammoth Collection* (1883) and assorted folk tunes. Nothing is downloaded. Each tune becomes a list of notes (pitch, length in beats); chords keep their top note. Tunes with identical melodies up to key share a group.

**Making it key-, tempo- and repeat-proof** (`features.py`). People hum in any key, at any speed, and run held notes together. So repeated notes are merged, pitch becomes intervals or a contour with the median removed, and time becomes ratios between neighbouring notes or is stretched to fill the window.

**Stage 1: Voyager** (`search.py`). Every tune is cut into overlapping windows of 8 notes (346,328 windows), each described by 23 numbers: its pitch contour and its intervals. A hum is cut the same way; each hum window fetches its 60 nearest tune windows from the HNSW index, and tunes collect a vote from each hum window, weighted by closeness. The top 300 tunes go on.

**Stage 2: alignment** (`align.py`). Smith-Waterman local alignment of the hum against each candidate, scoring both the interval (pitch) and the duration ratio (rhythm) of each note, so a hum can match any stretch of a tune and pay a small price for a missing, extra or wrong note. It's vectorised across candidates: with a linear gap penalty, the within-row step `H[j] = max(score[j], H[j-1] - gap)` is a running maximum, so `np.maximum.accumulate` replaces the inner loop.

**Transcription** (`transcribe.py`). Basic Pitch runs on ONNX Runtime. Its output is reduced to one melody line: overlapping notes keep the louder, faint and very short notes are dropped, short notes pitched between their neighbours are treated as the voice sliding, and a note an octave away from both neighbours is folded back.

**The hum simulator** (`hum.py`). A singer takes an excerpt (from the start 30% of the time), moves it to a comfortable key and tempo, and makes mistakes at a rate set by their skill: pitch wobble, drift off key, wrong, dropped and extra notes, uneven rhythm. A synthetic voice hums it with slides, vibrato and breaths. Pedalboard then records it like a phone in a room: band limits, reverb, compression, background noise at 10 to 30 dB SNR, and an MP3 round trip.

**The evaluation** (`evaluate.py`). 600 different tunes, 200 per singer level, drawn at random from tunes not used in the 97-tune pilot. Every hum is searched three ways (perfect, Basic Pitch, pYIN), each with the two-stage search and against every tune. Accuracy has Wilson 95% intervals; paired comparisons use a bootstrap over hums.

## Try it

```bash
git clone https://github.com/megangadiparthy/earworm && cd earworm
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pip install --no-deps basic-pitch==0.4.0     # its declared dependencies pin an old TensorFlow; Earworm only needs its ONNX model

earworm build                                # parse the tunes and build the index (one time, a few minutes)
earworm demo "Enchanted Valley"              # simulate an average singer humming it, save hum.wav, search
earworm search my_hum.wav                    # your own hum: 5 to 10 seconds, any key
```

```
Simulated an average singer humming 'The Enchanted Valley' for 8.3 s -> hum.wav

Heard 15 notes: Eb4 C#4 F4 G4 G4 Bb4 F4 C#4 Eb4 Eb4 C#4 Bb3 F#3 Ab3 G3
Searched 12,937 tunes in 13 ms (247 candidates from Voyager, then alignment).

 1. The Enchanted Valley  [oneills1850]  score 0.67
 2. Wol auf, ihr frommen Deutschen!  [essenFolksong]  score 0.39
 3. Be Easy You Rogue!  [oneills1850]  score 0.36
 ...
The right tune came #1.
```

An average singer through Basic Pitch gets the right tune first 44% of the time, so other tunes and `--seed` values will often miss. Try `--singer good`, or `--transcriber pyin`.

`earworm evaluate` reproduces every number above (about 20 minutes on 2 cores) and `earworm figures` redraws the charts. `pytest` runs the tests (`pytest -m "not slow"` skips the one that runs Basic Pitch).

## Limitations

- **The hums are simulated.** The simulator states its assumptions and lets skill be controlled, but real hums have varied timbre, breath noise, vowels and wilder rhythm, and real people misremember tunes in ways that aren't random. The next step is 30 or more real hums from different people, reported in the same tables.
- **Folk tunes, not pop songs.** The database is sheet-music melodies. For a streaming catalogue the hard part is the database: each track needs a melody line extracted from the mixed audio, which is a harder transcription problem than a hum.
- **Handcrafted features.** The window vectors are designed, not learned. A learned embedding (contrastive training on pairs of simulated hums and melodies) would likely raise stage-1 recall, which is where most of the two-stage loss is.

## Credits and licenses

Earworm's code is MIT-licensed. It uses Spotify's [Basic Pitch](https://github.com/spotify/basic-pitch) (Apache 2.0; Bittner et al., "A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation", ICASSP 2022), [Voyager](https://github.com/spotify/voyager) (Apache 2.0) and [Pedalboard](https://github.com/spotify/pedalboard) (GPL-3.0, used only by the hum simulator); [music21](https://github.com/cuthbertLab/music21) (BSD-3) and its bundled corpus; and pYIN (Mauch and Dixon, ICASSP 2014) as implemented in [librosa](https://librosa.org).

A larger archive of Irish tunes was considered and not used, because its license forbids processing the data with AI tools.
