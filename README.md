# Spoken language identification: SVM, MLP, GMM & HMM

Can a model tell **English from French** from a few seconds of speech, and does it learn the **language** or just the
**voice**? Three notebooks, each one questioning the previous result.

| Part | Notebook | Question | Key result |
|---|---|---|---|
| **1** | [`part1-svm-mlp/projet_langues.ipynb`](part1-svm-mlp/projet_langues.ipynb) *(French)* | Classic pipeline: denoising, 3 s windows / 20 ms frames, acoustic + prosodic + phonetic features, **SVM vs MLP** | **100 %** on held-out audio, but only **one narrator per language** |
| **2** | [`part2-hmm-new-speakers/hmm_new_speakers.ipynb`](part2-hmm-new-speakers/hmm_new_speakers.ipynb) | 22 speakers: does it work on **never-heard voices**? Does keeping the **order of sounds** (HMM) help? | SVM **92 % → 46 %** on new voices; HMM ≈ GMM (order adds nothing at 20 ms) |
| **3** | [`part3-fleurs/fleurs_same_sentences.ipynb`](part3-fleurs/fleurs_same_sentences.ipynb) | Fix the data: **FLEURS**, same sentence pool in both languages, disjoint speakers, gender-balanced | **75 %** with features chosen honestly on the dev split (formants + SVM); hand-picked versions ≈ 56-60 %; raw MFCC models fall below chance due to a recording shift |
| **4** | [`part4-normalisation-rhythm-deltas/enhancing_features.ipynb`](part4-normalisation-rhythm-deltas/enhancing_features.ipynb) | Keep frequency-based features; add speaker normalisation, rhythm, deltas (all chosen on dev) | No gain over 75 %; normalisation **closes the gender gap** (62/85 → 70/67) at a cost in accuracy; rhythm proxy and deltas add nothing |
| **5** | [`part5-ngram-units/ngram_units.ipynb`](part5-ngram-units/ngram_units.ipynb) | Home-made sound "alphabet" (GMM tokeniser, trained from scratch) + n-grams: does the **order of sounds** help? | **Yes**: 2/3-grams beat 1-grams in all 12 settings; best **76.8 %** on new speakers with a much smaller gender gap (73 / 81); a dev-chosen threshold balances English/French recall (74 / 74) at 74.3 % |
| **6** | [`part6-cnn-svm-mlp/projet_langues_complet.ipynb`](part6-cnn-svm-mlp/projet_langues_complet.ipynb) | Aicha's course parts 1 + 2 in one notebook (in French; part 1 unchanged, part 2 appended): CNN + SVM and CNN + MLP hybrids on Part 1's data, CNN on Mel spectrograms (2D) vs on the 150 × 20 feature matrix (1D) | All 8 models 100 % (one speaker per language); with noise (10 dB, denoised) the spectrogram CNN keeps ≈ 95 % vs 69-74 % for hand-made features; hybrids add no gain |

## What we learned

1. **Part 1's 100 % was mostly speaker recognition.** With one narrator per language, a model can separate the two
   voices without knowing anything about language. Tested on new speakers, the same pipeline is a coin flip.
2. **Confounds beat models.** In Part 2 the French readers recited *fables and poems* and the English readers narrated
   *short stories*: "poem tone vs story tone" is easier to learn than French vs English.
3. **A bare HMM doesn't see "spelling".** It is Markov (one step of memory), and one step is 20 ms, so it mostly learns
   how long sounds last (transition matrices are dominated by "stay"), not which sound follows which (**phonotactics**).
   The fix is bigger units: a phone recogniser plus n-grams (**PRLM**).
4. **Normalise the recording.** CMN (subtracting each clip's mean MFCC) removes microphone / loudness offsets; without
   it, a train→test loudness shift pushed FLEURS results *below* 50 %.
5. **Data first, then model:** many speakers, no confounds, normalised conditions; then a model with long enough memory.
6. **Choose on validation, never on test.** With FLEURS' dev split (new speakers) for feature selection, the SVM on
   formants alone reached 75 % on test. Clip-level cross-validation would have been misleading (73.7 % vs 55.7 % on new
   speakers) because voices repeat across clips.
7. **Measure better before adding more.** Part 4's enhancements didn't beat formants alone; normalising out the
   speaker closed the gender gap but cost accuracy, showing part of the 75 % was speaker-specific. The formant
   estimate is fragile (F3 missing on 41 % of voiced frames), and the voiced/unvoiced rhythm proxy can't see syllables.
8. **Order helps once the unit is a sound, not 20 ms.** Turning frames into home-made sound units and counting
   2-grams (which sound follows which) beat counting units alone in every setting: the language's "spelling".

## Repository layout

```
audio/
  originaux/      Part 1 audio: Babbitt (LibriVox, English), francais.mp3, arabic.mp3
  locuteurs/      Part 2: 20 LibriVox volunteer readers (10 EN, 10 FR) + locuteurs.json (reader names, sources)
  fleurs/         Part 3: gender-balanced FLEURS subset, train / dev / test (mp3, 48 kbps) + fleurs_subset.json
part1-svm-mlp/            notebook (French), feature table (CSV), French README
part2-hmm-new-speakers/   notebook
part3-fleurs/             notebook
part4-normalisation-rhythm-deltas/  notebook (reuses Part 3's feature cache)
part5-ngram-units/        notebook (reuses Part 3's feature cache)
part6-cnn-svm-mlp/        notebook (French, uses audio/originaux)
```

All notebooks are saved **with their outputs**, so results and figures are visible on GitHub without running anything.

## Running

```bash
pip install librosa noisereduce scikit-learn hmmlearn pandas matplotlib seaborn tqdm
jupyter notebook
```

Run each notebook from its own folder (paths are relative to `../audio`). Parts 2 and 3 cache their extracted features
(`*.npz`, not committed). The first run recomputes them, about 10-20 minutes per notebook.

## Sources

- Course material: Yassine Ben Ayed (ISIMS Sfax), *Reconnaissance automatique de la parole* and
  *Identification automatique des langues*.
- [LibriVox](https://librivox.org): public-domain audiobooks read by volunteers.
- [FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., 2022, CC-BY 4.0).
- `francais.mp3` and `arabic.mp3` came with the original course project; their source is unknown.
