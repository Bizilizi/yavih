# minds14_intent — setup

## Obtain the data

Source: PolyAI's original MInDS-14 release, one archive in the dataset's Hugging Face repository
(https://huggingface.co/datasets/PolyAI/minds14), pinned as
`PolyAI/minds14@75900a7c6f93f014f25b50d16596a6da89add3a5 data/MInDS-14.zip`. Public: no account, no agreement, no
`huggingface_hub` needed (one HTTPS download). Later revisions of the repository hold the same data as
per-language parquet files; the pinned revision keeps the original archive, which is what the steps read.

Licence, as PolyAI states it: the archive's `license.md` says **Creative Commons Attribution-NonCommercial-ShareAlike
4.0 International** (CC BY-NC-SA 4.0); the Hugging Face dataset card says "All datasets are licensed under the
Creative Commons license (CC-BY)" (card metadata `cc-by-4.0`, which mteb repeats). Treat it as non-commercial and
cite the paper.

```bash
yavih bench prepare minds14_intent       # lists the prepare steps
yavih bench prepare minds14_intent 01    # root = $(yavih config get minds14_intent.media_root); ROOT=/path overrides
#   https://huggingface.co/datasets/PolyAI/minds14/resolve/75900a7c6f93f014f25b50d16596a6da89add3a5/data/MInDS-14.zip
#   -> <root>/MInDS-14.zip, 471 355 396 B
#   sha256 MInDS-14.zip == 595c040b4c5fba0cfa55138f4954ef68ee4d38bad2bb46d620feb75b40f476fc
yavih bench prepare minds14_intent 02    # extract and verify (python with soundfile)
#   MInDS-14/text.zip (sha256 4aa76a05fa8a8aeb1301e7dd8148031e7948516a82b9e990409c46bd0fff9316) -> <root>/MInDS-14/text/<lang>.csv
#   MInDS-14/license.md, MInDS-14/aux-en.csv -> <root>/MInDS-14/
#   the 6 951 wavs of the 12 evaluated languages -> <root>/audio/<lang>/<INTENT>/<file>.wav
#   every wav: WAV, 8 kHz, mono (G.711 mu-law); digest of the sorted sha256sum list ==
#   5e10b419dccce90ad2ce82bf6f01c919491b145cf9a709ef4cfdeba6485e9127
yavih bench prepare minds14_intent 03    # re-freeze (byte-identical) and yavih bench verify
```

* Size: the download is 0.47 GB; the extracted wavs are 626 209 184 B (`budget.media_gb: 0.626`). Step 02 unpacks the
  inner `audio.zip` (0.47 GB) to a temporary file next to the archive and deletes it; peak disk about 1.6 GB.
  Keep `MInDS-14.zip`: `make_manifest.py` reads the csvs from it.
* Which wavs: the 12 language varieties MAEB evaluates (cs-CZ, de-DE, en-GB, es-ES, fr-FR, it-IT, ko-KR, nl-NL,
  pl-PL, pt-PT, ru-RU, zh-CN). en-AU and en-US are in the archive and not extracted (MAEB does not score them).
* Layout: the archive's directories are `<lang>~<INTENT>/`; a manifest media path admits no `~`, so step 02 writes
  `audio/<lang>/<INTENT>/<file>.wav`. The wav bytes are the archive's, unchanged.
* MAEB itself reads `mteb/minds14-multilingual` (a parquet copy at revision `58d73d2c`). Its rows are the csvs' rows
  in the same order, checked row by row; it is not needed here.
* Data root: `media_root` defaults to `${data.root}/minds14`. Elsewhere set
  `YAVIH_DATA__MINDS14_INTENT__MEDIA_ROOT=/path/to/minds14` or, in `~/.config/yavih/config.toml`:

```toml
[data.minds14_intent]
media_root = "/path/to/datasets/minds14"
```

## Dependencies

None to install (`external: []`). What computes the number:

* scorer: MAEB's (mteb, https://github.com/embeddings-benchmark/mteb @ `9ce1378a8cc2c92d68a8caf54f138f79de02cba7`,
  Apache-2.0), the aggregation of `mteb/abstasks/classification.py` (`accuracy_score` per fold,
  `_calculate_avg_scores` per language subset) and the task's mean over its 12 subsets, transcribed in `eval.py`
  (`acc_lang_mean`, `acc_per_language`); importing mteb (a large package) for a mean of accuracies is not worth it;
* procedure (folds): mteb's `_evaluate_subset_cross_validation` (`KFold(n_splits=5, shuffle=True,
  random_state=42)` per subset; `mteb/tasks/classification/multilingual/m_in_ds14.py` for the subsets, the label
  and `n_splits`) with scikit-learn's `KFold` test-fold iterator (https://github.com/scikit-learn/scikit-learn
  @ 1.9.0, `sklearn/model_selection/_split.py`, BSD-3-Clause) copied into `make_manifest.py`
  (`kfold_test_folds`, prepare time only; equal to sklearn's on every language);
* readout: yavih's core `clf` probe, one per (language, fold) (`eval.py` `run_minds14`). MAEB's own readout,
  scikit-learn `LogisticRegression` on 8 clips per intent, is not used (see `metrics.notes`).

Prepare-time tools: `curl`, `sha256sum`, `zcat`, and a python with `numpy` and `soundfile` for steps 02 and 03 (the
yavih `[media]` extra has them). The bridge decodes with its own stack (the template uses `soundfile`, which reads
mu-law wavs, and `torchaudio` to resample).

## Input contract

One stream, `audio` (`kind: audio`, `layout: dir`, manifest column `rel_path` = `audio/<lang>/<INTENT>/<file>.wav`
under `media_root`). Per row the reader hands over a `RawStream` over the stored wav, byte for byte (`path`,
`bytes()`, `open()`): RIFF WAV, G.711 mu-law, 8 kHz, mono, 1.37 to 67.9 s long (median 8.3 s). Nothing is decoded,
resampled, trimmed, padded or normalized.

* Guaranteed `info` keys: `duration_s`, `sample_rate` (8000), `n_samples`, `channels` (1), `container` (`wav`),
  `bytes`, from the site census (`$YAVIH_HOME/media_info/minds14_intent-<manifest_hash12>.jsonl.gz`) or a live
  header probe. `duration_s` and `n_samples` differ from clip to clip.
* Facts (`meta["facts"]`): none. `protocol.clip_seconds` is null: the clips have no common length.
* Materialization: none. The task sets no clip length: MAEB resamples each clip to the model's rate with torchaudio's
  `Resample` at its defaults, and each model's wrapper decides the length it encodes (its wav2vec2 wrapper the whole
  clip, its Whisper wrapper the first 30 s). Here the bridge does both and declares them (the template's default is
  the whole clip, MAEB's wav2vec2 wrapper's choice).
* Splits: each manifest `split` value `<lang>_f<k>` (`cs_cz_f0` … `zh_cn_f4`, 97 to 140 rows) is read as its own
  split; features must not depend on the split or the batch. The transcriptions in PolyAI's csvs are never handed
  over.
* The bridge decides and declares in `describe()["input"]["audio"]` (recorded with every number): the temporal
  rule (`full` alone = the whole clip, MAEB's wav2vec2 wrapper's; `full` with `max_s` = a cap; `span` = a cut; `custom` = anything else),
  the resampler and target rate, the front end, the normalization constants with their source, and the decoder. It
  reports per clip `used = {"audio": {"samples": [[lo, hi]], "pad": [left, right]}}` in native-rate (8 kHz) samples.

```yaml
handed_over:
  audio: "the MInDS-14 wav exactly as stored (RIFF WAV, G.711 mu-law, 8 kHz, mono, 1.37 to 67.9 s, median 8.3 s); nothing decoded, resampled, trimmed or padded"
info:
  audio: [duration_s, sample_rate, n_samples, channels, container, bytes]
facts: []
materialize: null
```

## Output contract

`[N, D]` per clip, `N` and `D` fixed for every row of every split (`shape: fixed`); `dtype` float16 or float32.
The scorer is the core `clf` probe (run once per language and fold) and needs no positions (`requires.pos: []`,
`requires.streams: []`), so `pos_mode: none` is fine; a bridge may write `per_sample` pos in media coordinates
(`t` = token centre / `duration_s` of the stored clip, `y = x = -1` for audio). No spatial targets
(`target_frame: null`). What validate checks on every member: the reported audio ranges lie inside
`[0, n_samples]` (`E_TIMES_OUT_OF_MEDIA`), they and the padding equal the declared rule evaluated on the row's
`info` within one sample (`E_RULE_MISMATCH`; a `custom` rule is a legitimate opt-out, `N_RULE_CUSTOM`), canaries
re-encoded in another batch composition agree within `1e-5` rel-L2 (`E_BATCH_INVARIANCE`). Eligibility for `clf`
is the default.

```yaml
shape: fixed
coordinates: media
target_frame: null
requires:
  pos: []
  streams: []
  grid: null
  t_bins: null
```

## Prepare & verify

```bash
yavih bench prepare minds14_intent 02               # 6951 wavs, headers, digest
yavih bench prepare minds14_intent 03               # make_manifest.py + bench verify
yavih bench verify minds14_intent --census --json   # writes the media-info table once per site
```

No derived files, no prepare-time transform. Success: step 02 ends `=== OK: 6951 wavs`; step 03 prints
`manifest.csv (decompressed): OK` and `classes.csv: OK`, and `bench verify` reports `status verified`, all 60
splits present, a successful decode sample; with `--json`, `labels_ok`, `manifest_sha_ok` and
`curation_invariants_ok` are true.

Then `yavih bridge check <bridge.py> --bench minds14_intent --out minds14_intent.profile.json` must report
`invariance.rerun_bit_identical: true`, `batch_rel_l2` and `order_rel_l2` ≤ `1e-5`, and
`rules_checked: {audio: {temporal: "full"}}` (or your declared rule). `yavih plan smoke` runs the chain on 180
marked rows (three per split) before the full run.

## Gotchas

* **8 kHz telephone audio.** A 16 kHz model needs every clip resampled (per clip, deterministic, declared);
  MAEB uses `torchaudio.transforms.Resample` at its defaults. Feeding 8 kHz samples as 16 kHz passes validation and
  ruins the features.
* **Mu-law, not PCM.** The wavs are G.711 mu-law; `soundfile` (libsndfile) decodes them to float. A decoder that
  reads the data chunk as PCM_16 by hand gets noise.
* **Long and variable clips.** 1.37 to 67.9 s; 349 clips are longer than 30 s. Run one clip per forward (or mask
  the padding), and pool to a fixed `N`: never pad every clip to the batch maximum (batch invariance fails) and
  never truncate silently. A model with a length limit declares its cap (`full` with `max_s`).
* **60 splits.** Extraction runs per split (`cs_cz_f0` … `zh_cn_f4`); the probe trains 60 times, each on one
  language's four other folds. Do not merge languages or re-split: the folds are MAEB's KFold draw.
