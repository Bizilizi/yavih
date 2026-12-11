# libricount — setup

## Obtain the data

Source: Zenodo record 1216072 (https://zenodo.org/records/1216072, DOI 10.5281/zenodo.1216072), "LibriCount, a
dataset for speaker count estimation", published by the dataset's authors (Stöter, Chakrabarty, Habets, Edler,
2018-04-16). One archive, `LibriCount10-0dB.zip`, 832 499 962 B, md5 `30c8f844dc59fa65d216d53db9dc37e2` (as Zenodo
lists it, and as HEAR 2021's `libricount` task pins it). No account or agreement.

Licence: **CC BY 4.0** (the Zenodo record): use, share and adapt with attribution. The mixtures are made from
LibriSpeech test-clean utterances (CC BY 4.0 as well).

```bash
yavih bench prepare libricount       # lists the prepare steps
yavih bench prepare libricount 01    # root = $(yavih config get libricount.media_root); ROOT=/path overrides
#   curl https://zenodo.org/records/1216072/files/LibriCount10-0dB.zip?download=1 -> $ROOT/LibriCount10-0dB.zip
#   md5    == 30c8f844dc59fa65d216d53db9dc37e2
#   sha256 == b48ccb615800c870472fe24013b9506270a558d533da5394998afa055f7dda0e
#   unpack test/ (5 720 wavs + 5 720 jsons) and README.md; __MACOSX/ is skipped
yavih bench prepare libricount 02    # verify: every unpacked file against the archive's size and CRC, the wav headers, the tree digest
yavih bench prepare libricount 03    # re-derive the manifest (--check) and yavih bench verify
```

* Size: the archive is 0.83 GB; the 5 720 unpacked wavs are 915 451 680 B (`budget.media_gb: 0.915`). Keep the
  archive next to them: `make_manifest.py` reads its file list and annotations. About 1.8 GB in all.
* Zenodo rate-limits: after a few requests from one address in a short time it answers `403 Forbidden`. Step 01
  makes one request; if it gets a 403, wait and rerun it, or fetch the same Zenodo URL from a machine with another
  network address and put the file at `$ROOT/LibriCount10-0dB.zip`: step 01 then checks its md5 and sha256 and
  skips the download. This Zenodo record is the only source: never take a copy hosted elsewhere.
* HEAR's own build of the task is public and not needed: Zenodo record 6332517,
  `hear2021-libricount-v1.0.0-hear2021-full-48000.tar.gz`, 2 453 671 038 B, md5 `d1fc5d4bba6036aacfb489b471ccb23f`
  (the clips resampled to 48 kHz, with HEAR's fold files). Its fold files agree with the manifest: all 5 720 clips are
  in the same fold with the same count. To re-check, put the archive at `<media_root>/hear/` and run
  `python "$(yavih bench path libricount)/make_manifest.py" --hear-archive <archive>` (exit 0: they agree; it also
  checks the md5) or the folder test `test_hear_archive_staged`. Do not feed its 48 kHz wavs to the bridge: the
  benchmark reads the authors' 16 kHz originals.
* Data root: `media_root` defaults to `${data.root}/libricount`. Elsewhere set
  `YAVIH_DATA__LIBRICOUNT__MEDIA_ROOT=/path/to/libricount` or, in `~/.config/yavih/config.toml`:

```toml
[data.libricount]
media_root = "/path/to/datasets/libricount"
```

## Dependencies

None to install (`external: []`). The evaluation is copied into the folder (rung 2 of the contributing guide: the
official code of the suite and of the dataset's authors, neither usable as a wheel):

* scorer, headline: hear-eval-kit (https://github.com/hearbenchmark/hear-eval-kit @
  `855964977238e89dfc76394aa11c37010edb6f20`, tag v2021.1.3, Apache-2.0) `heareval/score.py` (`Top1Accuracy`) and
  `heareval/predictions/task_predictions.py` (`aggregate_test_results`, `data_splits_from_folds`) -> `hear_score.py`,
  called by `eval.py` (`heareval` pins `numpy==1.19.2` and TensorFlow, and its `score.py` imports torch, `sed_eval`
  and `dcase_util`);
* scorer, count error: CountNet (https://github.com/faroit/CountNet @ `ae15e1ac096862667a7bfdedf0b67a70a7543edd`,
  the dataset authors' repository, MIT) `eval.py` (`mae`, `mae_by_count`) -> `countnet_mae.py`, called by `eval.py`
  (the repository is no package; its `eval.py` imports Keras at module scope);
* folds: hear-preprocess (https://github.com/hearbenchmark/hear-preprocess @ `610d864b2c0f7064eaeced98ee8992d3914d58f1`,
  v2021.1.1, Apache-2.0) `hearpreprocess/secrettasks/hearsecrettasks/libricount.py` (task config, label) and
  `hearpreprocess/pipeline.py` (file stem, `split_k_folds`) -> `hear_split.py`, called by `make_manifest.py`
  (prepare time only);
* readout: yavih's core `clf` probe (no HEAR code: HEAR trains its own MLP with a grid search).

Prepare-time tools: `curl`, `md5sum`, `sha256sum`, and a python with `numpy` and `soundfile` for steps 01 to 03
(the yavih `[media]` extra has it). The bridge decodes with its own stack (the template uses `soundfile`).

## Input contract

One stream, `audio` (`kind: audio`, `layout: dir`, manifest column `rel_path` = `test/<clip_id>.wav` under
`media_root`). Per row the reader hands over a `RawStream` over the stored wav, byte for byte (`path`, `bytes()`,
`open()`): RIFF PCM_16, 16 kHz, mono, exactly 80 000 samples (5.0 s) for every clip. Nothing is decoded,
resampled, trimmed, padded or normalized, and no statistic is computed.

* Guaranteed `info` keys: `duration_s` (5.0), `sample_rate` (16000), `n_samples` (80000), `channels` (1),
  `container` (`wav`), `bytes` (160 044), from the site census
  (`$YAVIH_HOME/media_info/libricount-<manifest_hash12>.jsonl.gz`) or a live header probe.
* Facts (`meta["facts"]`): none. `protocol.clip_seconds` is 5.0, a fact about the media.
* Materialization: none. HEAR's preprocessing trims or zero-pads every clip to 5.0 s (a no-op here) and resamples it
  to the model's rate; here the bridge resamples, and declares it (the template's temporal rule is HEAR's).
* Folds: each manifest `split` value `fold00` … `fold04` is read as its own split (1 144 rows each); features must
  not depend on the fold or the batch.
* The bridge decides and declares in `describe()["input"]["audio"]` (recorded with every number): the temporal
  rule (`full` with `max_s` and `pad_to_s` = HEAR's trim and zero-pad, `full` alone = the stored clip, `span` = a
  cut, `custom` = anything else such as windowing), the resampler and target rate, the front end, the
  normalization constants with their source, and the decoder. It reports per clip
  `used = {"audio": {"samples": [[lo, hi]], "pad": [left, right]}}` in native-rate samples.

```yaml
handed_over:
  audio: "the LibriCount wav exactly as stored (RIFF PCM_16, 16 kHz, mono, 80 000 samples = 5.0 s); nothing decoded, resampled, trimmed or padded"
info:
  audio: [duration_s, sample_rate, n_samples, channels, container, bytes]
facts: []
materialize: null
```

## Output contract

`[N, D]` per clip, `N` and `D` fixed for every row of every fold (`shape: fixed`); `dtype` float16 or float32.
Readout `clf` needs no positions (`requires.pos: []`, `requires.streams: []`), so `pos_mode: none` is fine; a
bridge that keeps time × frequency tokens may write `per_sample` pos in media coordinates (`t` = token centre /
`duration_s`, `-1` for a token centred in padding the bridge added; `y = x = -1` for audio). No spatial targets
(`target_frame: null`). What validate checks on every member: the reported audio ranges lie inside
`[0, n_samples]` (`E_TIMES_OUT_OF_MEDIA`), they and the padding equal the declared rule evaluated on the row's
`info` within one sample (`E_RULE_MISMATCH`; a `custom` rule is a legitimate opt-out, noted as `N_RULE_CUSTOM`),
canaries re-encoded in another batch composition agree within `1e-5` rel-L2 (`E_BATCH_INVARIANCE`), pos in
`[0, 1] ∪ {-1}`. Eligibility for `clf` is the default.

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
yavih bench prepare libricount 02               # 5720 wavs + 5720 jsons vs the archive, headers, digest
yavih bench prepare libricount 03               # make_manifest.py --check + bench verify
yavih bench verify libricount --census --json   # writes the media-info table once per site
```

No derived files, no prepare-time transform. Success: step 02 prints `=== OK: 5720 wavs and 5720 jsons match the
archive; headers and the audio digest match ===`; step 03 prints `--check: manifest.csv identical … classes.csv
identical` and `bench verify` reports `status verified`, every fold present (1 144 each), and a decode sample with
no failure; with `--json`, `labels_ok`, `manifest_sha_ok` and `curation_invariants_ok` are true.

Then `yavih bridge check <bridge.py> --bench libricount --out libricount.profile.json` must report
`invariance.rerun_bit_identical: true`, `batch_rel_l2` and `order_rel_l2` ≤ `1e-5`, and
`rules_checked: {audio: {temporal: "full"}}` (or your declared rule).

## Gotchas

* **The answer is in the file name.** `clip_id` and the wav's name start with the speaker count
  (`7_a1b2c3.wav` holds 7 speakers), and the `.json` next to each wav lists the speakers. A bridge must read the
  audio only: never the name, the path or the annotation (`bridge check` scrambles `clip_id`; it cannot catch a
  bridge that parses the path).
* **Level is a cue, keep it as the model would.** The mixtures are peak-normalized, so their RMS level rises gently
  with the count, and a 0-speaker clip is low-level noise rather than silence, usually far quieter than a clip with
  speech (median RMS 0.0035 against 0.11 to 0.16), but not always: 25 of the 520 are louder than the quietest clip
  with speech. Per-clip loudness or peak normalization is allowed only when it IS the model's documented recipe
  (declare it in `norm`).
* **The folds are HEAR's, not speaker-independent.** All 40 LibriSpeech speakers appear in every fold. Do not
  re-split by speaker (the `speaker_ids` column): that gives other numbers.
* **Vocabulary.** The logit index is the count: `classes.csv` lists `0` … `10` at indices 0 … 10 (as HEAR's
  `labelvocabulary.csv`), and `count_mae` reads the argmax index as the predicted count.
* **Already 16 kHz.** Resample only when the model's rate differs, per clip, and declare the resampler; HEAR
  resampled with SoX (`soxr`). A model with a shorter window covers the 5 s with fixed windows rather than a centred
  cut, unless a cut is its documented recipe (then declare a `span` rule).
