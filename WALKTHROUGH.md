# Earworm walkthrough

Read this before you talk about Earworm in an interview. Every number is in `results/evaluation.json`.

## The 30-second version

"Earworm is hum-to-search: you hum a few seconds of a tune and it finds it among 12,937 public-domain melodies. It's built on three of Spotify's open-source projects. Basic Pitch turns the hum into notes, Voyager does the fast nearest-neighbour search, and Pedalboard simulates the phone recordings I tested it on. The search has two stages, like most production retrieval: Voyager narrows thirteen thousand tunes to 300 candidates in a few milliseconds, then a careful alignment re-ranks them. I measured it the honest way, on hums from tunes I never tuned on, at three singer skill levels, and compared it with a perfect transcriber and with searching everything. The biggest lesson was in transcription: Basic Pitch rounds every note to a piano key, people don't sing on piano keys, and using the pitch-bend output the model already produces fixed a large part of that. And I report that the simple baseline, pYIN, still beat it by about 4 points on my simulated hums, because a clean synthetic voice is exactly what pYIN is built for. Real hums are the test that would settle it."

## Walk the code in this order

1. **`corpus.py`**: where the tunes come from (music21's bundled public-domain collections), how ABC notation becomes a note list, and the duplicate groups. Mention why I didn't use a larger archive: its license forbids processing with AI tools.
2. **`features.py`**: the three invariances: key (median-subtracted contour, intervals), tempo (time normalised to the window), and held notes (collapsing repeats). `test_window_vector_ignores_key_and_tempo` proves the first two.
3. **`search.py`**: stage 1 builds 8-note windows (hop 2) for every tune into one Voyager HNSW index; a hum's windows each fetch 60 neighbours and tunes collect soft votes. Stage 2 aligns the top 300.
4. **`align.py`**: Smith-Waterman on (interval, log-duration-ratio) pairs, vectorised across candidates. The trick worth explaining: with a linear gap penalty, the within-row dependency `H[j] = max(cur[j], H[j-1] - gap)` is a running maximum, so `np.maximum.accumulate` replaces the inner loop.
5. **`transcribe.py`**: Basic Pitch reduced to one melody line, with the pitch-bend fix and the glide and octave cleanup; pYIN as the baseline.
6. **`hum.py`**: the simulator: singer errors, the synthetic voice, and Pedalboard's phone-in-a-room chain.
7. **`evaluate.py`**: the query set (pilot tunes excluded), the metrics, and the experiments.

## Design decisions you'll be asked about

**Why two stages?** Alignment is accurate but costs about 0.4 seconds against every tune; an index lookup costs a few milliseconds but is approximate. Candidate generation plus re-ranking gets most of the accuracy for a fraction of the time, which is the same shape as Spotify's search and recommendation stacks. The README compares both.

**Why windows of 8 notes?** A hum can start anywhere in a tune, so stage 1 has to match pieces, not whole tunes. Eight notes is long enough to be distinctive and short enough that a 5-second hum still contains a few windows. The database uses a hop of 2 (fewer vectors), the query a hop of 1 (so some query window lines up with every database window).

**Why soft votes?** Each hum window returns tune windows; a tune that several hum windows agree on is a better bet than one lucky close match. Each window votes once per tune, weighted by `exp(-distance / 2)`.

**Why Smith-Waterman and not DTW?** Local alignment lets the hum match any part of the tune without paying for the rest, and its gap penalty handles a dropped or extra note. Scoring intervals (not pitches) makes it key-invariant; scoring duration ratios makes it tempo-invariant.

**Why simulate hums?** There is no public set of hums of these tunes, and recording hundreds myself would test only my own voice. The simulator states its assumptions and lets me control singer skill. The perfect-transcription column separates search errors from transcription errors. The real test is people humming, which `earworm search my_hum.wav` supports.

**Why did Basic Pitch need help?** It's a general-purpose, polyphonic transcriber trained mostly on instruments, and it rounds each note to a semitone. A singer drifting a third of a semitone flat turns into wrong intervals. The model also outputs pitch bends in thirds of a semitone; averaging them per note cut the median pitch error from 0.32 to 0.22 semitones on simulated hums. Its default thresholds split held notes; raising the onset threshold to 0.7 and the minimum note length to 120 ms fixed that. Both were tuned on hums of 97 pilot tunes that the evaluation excludes.

**What does Voyager's E4M3 storage buy?** It stores each vector component as an 8-bit float instead of 32-bit, so the index is about 4x smaller, at the cost of some precision in distances. The README measures what that costs in stage-1 recall.

## Questions to expect, and honest answers

- *Would it work on real hums?* The simulator is a stand-in. Real hums have more varied timbre, breath noise and wilder rhythm. The pipeline takes any WAV file, so the next step is a few dozen real hums from different people.
- *How would it scale to Spotify's catalogue?* Stage 1 is an HNSW index, which scales to hundreds of millions of vectors; stage 2 cost depends only on the number of candidates. The hard part at that scale is the database: popular songs need a melody line extracted from audio, not from sheet music.
- *Why not learn the embedding?* A learned embedding (contrastive training on pairs of hums and melodies) would beat handcrafted windows; it needs a training set of hums, which the simulator could generate. That's the natural next experiment.
- *Why did pYIN beat Basic Pitch?* On all 600 hums, pYIN ranked the right tune first 3.8 points more often (95% CI +0.3 to +7.5). The simulated voice is one clean harmonic tone, which is pYIN's ideal case; Basic Pitch is a general model for any instrument and for chords, so I reduce its output to one line and some errors survive that. Basic Pitch was faster (155 vs 250 ms). I'd want real hums before choosing, and I'd try combining them: Basic Pitch's onsets with pYIN's pitch.
- *Where does the two-stage search lose accuracy?* Almost all in stage 1: when Voyager's 300 candidates include the right tune, alignment usually ranks it near the top. Re-ranking every tune adds about 6 points of top-10 accuracy for 13 times the time.
- *Why is the rough singer so much worse?* Wrong notes and drifting key compound over 7 seconds, and folk melodies are built from the same scale fragments, so many tunes are a near match. Humming longer helps; see the length figure.

## Things to try next

1. Record 30 real hums from different people and report the same tables.
2. Learn the window embedding with contrastive training on simulated hums.
3. Use Basic Pitch's contour output directly (frame-level pitch) instead of its notes.
