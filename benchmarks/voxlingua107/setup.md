# voxlingua107 — setup

## Obtain the data

Source: the development set of VoxLingua107 (https://cs.taltech.ee/staff/tanel.alumae/data/voxlingua107/), the
dataset's own page at TalTech: one archive, `dev.zip`, 444 130 458 B, 1 609 human-validated wavs of 33 languages.
Pinned download: `dev.zip md5 07fbd4732c97f28c10ec8dcfed4f600e` (the md5 HEAR 2021 pinned; the page still serves
that file, Last-Modified 2023-03-30), sha256 `54c352d2ecbcbc03a4bb24151750a287573a5c2738636387a2240700bb89d2d2`. No
account or agreement needed. The 6 628 h training set (107 per-language zips, about 600 GB) is not used.

Licence: **Creative Commons Attribution 4.0 International (CC BY 4.0)**; the copyright of the audio remains with the
owners of the source YouTube videos (dataset page). Attribute the dataset when you share derived data.

```bash
yavih bench prepare voxlingua107       # lists the prepare steps
yavih bench prepare voxlingua107 01    # root = $(yavih config get voxlingua107.media_root); ROOT=/path overrides
#   download https://cs.taltech.ee/staff/tanel.alumae/data/voxlingua107/dev.zip -> $ROOT/dev.zip
#   size 444130458, md5 07fbd4732c97f28c10ec8dcfed4f600e,
#   sha256 54c352d2ecbcbc03a4bb24151750a287573a5c2738636387a2240700bb89d2d2
#   extract the 972 wavs the manifest lists -> $ROOT/dev/<language>/<file>.wav (CRC-32 checked)
#   the archive's member names -> $ROOT/dev.zip.members (step 03 reads them when dev.zip is gone)
#   KEEP_ZIP=0 deletes dev.zip afterwards
yavih bench prepare voxlingua107 02    # verify: 972 wavs, 16 kHz mono PCM_16 headers, the tree digest
yavih bench prepare voxlingua107 03    # re-freeze (byte-identical) and yavih bench verify
```

* Size: the download is 0.44 GB; the 972 extracted wavs are 308 319 562 B (`budget.media_gb: 0.308`). One request
  of a minute or two; the extraction takes seconds.
* Which wavs: the 972 clips of the ten most frequent languages of the development set (ar, fa, fr, hy, nl, sv: 100
  each; da 99, lv 95, fi 93, et 85), exactly HEAR 2021's `vox_lingua_top10` task. The other 637 clips (23
  languages) stay in the zip.
* HEAR's own build of the task is public and not needed: Zenodo record 6332517,
  `hear2021-vox_lingua_top10-hear2021-full-48000.tar.gz`, 856 802 450 B, md5 `7fdbe75cbae48f30374c9186a3b841cf` (48 kHz,
  trimmed or padded to 18.64 s). Its fold files agree with the manifest: every one of the 972 clips is in the same
  fold with the same language. To re-check, put the archive at `<media_root>/hear/` (or point
  `YAVIH_VOXLINGUA107_HEAR_ARCHIVE` at it) and run
  `python "$(yavih bench path voxlingua107)/make_manifest.py" --hear-archive <archive>` (exit 0: they agree; it also
  checks the md5) or the folder test `test_hear_archive_staged`.
* Data root: `media_root` defaults to `${data.root}/voxlingua107`. Elsewhere set
  `YAVIH_DATA__VOXLINGUA107__MEDIA_ROOT=/path/to/voxlingua107` or, in `~/.config/yavih/config.toml`:

```toml
[data.voxlingua107]
media_root = "/path/to/datasets/voxlingua107"
```

## Dependencies

None to install (`external: []`). The evaluation is HEAR 2021's, copied into the folder (rung 2 of the contributing
guide: the suite's official code, not usable as a wheel, since `heareval` pins `numpy==1.19.2` and TensorFlow and its
`score.py` imports torch, `sed_eval` and `dcase_util`; `hearpreprocess` needs luigi and TensorFlow):

* scorer: hear-eval-kit (https://github.com/hearbenchmark/hear-eval-kit @ `855964977238e89dfc76394aa11c37010edb6f20`,
  tag v2021.1.3, Apache-2.0) `heareval/score.py` (`Top1Accuracy`) and `heareval/predictions/task_predictions.py`
  (`aggregate_test_results`, `data_splits_from_folds`) -> `hear_score.py`, called by `eval.py`;
* task and folds: hear-preprocess (https://github.com/hearbenchmark/hear-preprocess @
  `610d864b2c0f7064eaeced98ee8992d3914d58f1`, v2021.1.1, Apache-2.0)
  `hearpreprocess/secrettasks/hearsecrettasks/vox_lingua_top10.py` (the language label, `select_top_k_categories`)
  and `hearpreprocess/pipeline.py` (`relpath_to_unique_filestem`, `split_k_folds`) -> `hear_split.py`, called by
  `make_manifest.py` (prepare time only);
* readout: yavih's core `clf` probe (no HEAR code: HEAR trains its own MLP with a grid search).

Prepare-time tools: `curl`, `md5sum`, `sha256sum`, and a python with `numpy` and `soundfile` for steps 01 to 03
(the yavih `[media]` extra has them). The bridge decodes with its own stack (the template uses `soundfile`).

## Input contract

One stream, `audio` (`kind: audio`, `layout: dir`, manifest column `rel_path` = `dev/<language>/<clip_id>.wav`
under `media_root`). Per row the reader hands over a `RawStream` over the stored wav, byte for byte (`path`,
`bytes()`, `open()`): RIFF PCM_16, 16 kHz, mono, 1.70 to 19.93 s long (9.9 s on average; it varies per clip).
Nothing is decoded, resampled, trimmed, padded or normalized, and no statistic is computed.

* Guaranteed `info` keys: `duration_s`, `sample_rate` (16000), `n_samples`, `channels` (1), `container` (`wav`),
  `bytes`, from the site census (`$YAVIH_HOME/media_info/voxlingua107-<manifest_hash12>.jsonl.gz`) or a live header
  probe. `duration_s` and `n_samples` differ from clip to clip.
* Facts (`meta["facts"]`): none. `protocol.clip_seconds` is null: the clips have no common length.
* Materialization: none. HEAR's preprocessing trims or zero-pads every clip to 18.64 s and resamples it to the
  model's rate; here the bridge does both, and declares them (the template's default is HEAR's 18.64 s).
* Folds: each manifest `split` value `fold00` … `fold04` is read as its own split (194 or 195 rows); features must
  not depend on the fold or the batch.
* The bridge decides and declares in `describe()["input"]["audio"]` (recorded with every number): the temporal
  rule (`full` with `max_s` and `pad_to_s` = HEAR's trim and zero-pad, `full` alone = the stored clip, `span` = a
  cut, `custom` = anything else such as repeat padding), the resampler and target rate, the front end, the
  normalization constants with their source, and the decoder. It reports per clip
  `used = {"audio": {"samples": [[lo, hi]], "pad": [left, right]}}` in native-rate samples.

```yaml
handed_over:
  audio: "the VoxLingua107 dev wav exactly as stored (RIFF PCM_16, 16 kHz, mono, 1.70 to 19.93 s); nothing decoded, resampled, trimmed or padded"
info:
  audio: [duration_s, sample_rate, n_samples, channels, container, bytes]
facts: []
materialize: null
```

## Output contract

`[N, D]` per clip, `N` and `D` fixed for every row of every fold (`shape: fixed`); `dtype` float16 or float32.
Readout `clf` needs no positions (`requires.pos: []`, `requires.streams: []`), so `pos_mode: none` is fine; a
bridge that keeps time × frequency tokens may write `per_sample` pos in media coordinates (`t` = token centre /
`duration_s` of the stored clip, `-1` for a token centred in padding the bridge added; `y = x = -1` for audio),
per sample because the clips differ in length. No spatial targets (`target_frame: null`). What validate checks on
every member: the reported audio ranges lie inside `[0, n_samples]` (`E_TIMES_OUT_OF_MEDIA`), they and the padding
equal the declared rule evaluated on the row's `info` within one sample (`E_RULE_MISMATCH`; a `custom` rule is a
legitimate opt-out, noted as `N_RULE_CUSTOM`), canaries re-encoded in another batch composition agree within
`1e-5` rel-L2 (`E_BATCH_INVARIANCE`), pos in `[0, 1] ∪ {-1}`. Eligibility for `clf` is the default.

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
yavih bench prepare voxlingua107 02               # 972 wavs, headers, digest
yavih bench prepare voxlingua107 03               # make_manifest.py (dev.zip's sha256 and member list) + bench verify
yavih bench verify voxlingua107 --census --json   # writes the media-info table once per site
```

A tree that is already staged (`<media_root>/dev/` with the 972 wavs, and `dev.zip` or `dev.zip.members` next to it; a shared read-only
copy included): set `media_root` to it, skip step 01, and run step 02 and `yavih bench prepare voxlingua107 03 --
--check`, which compare and write nothing into the data root or the folder (the census and the data status go under
`$YAVIH_HOME`).

No derived files, no prepare-time transform. Success: step 02 prints `OK: 972 wavs, headers and audio digest match`;
step 03 prints `manifest.csv.gz unchanged`, the cut between `('et', 85)` and `('de', 82)`, folds 195 / 195 / 194 /
194 / 194, and `bench verify` reports `status verified`, every fold present, `decode sample ok=30 failed=0`; with
`--json`, `labels_ok`, `manifest_sha_ok` and `curation_invariants_ok` are true.

Then `yavih bridge check <bridge.py> --bench voxlingua107 --out voxlingua107.profile.json` must report
`invariance.rerun_bit_identical: true`, `batch_rel_l2` and `order_rel_l2` ≤ `1e-5`, and
`rules_checked: {audio: {temporal: "full"}}` (or your declared rule).

## Gotchas

* **The clips differ in length.** 1.70 to 19.93 s, 9.9 s on average; 47 clips are longer than HEAR's 18.64 s. A
  fixed-length model input pads most clips: pad every clip to the same length (HEAR: 18.64 s, the template's
  default), never to the longest clip of the batch (that fails batch invariance) and never with per-batch
  statistics. A model trained on shorter windows may run out of memory or position embeddings at 18.64 s: declare
  its own window instead.
* **Already 16 kHz.** Resample only when the model's rate differs, per clip, and declare the resampler; HEAR
  resampled with SoX (`soxr`).
* **The folds are HEAR's, not grouped by video.** HEAR draws its five folds over files: 131 of the 758 source
  YouTube videos have clips in more than one fold, so a model may partly recognise the channel or the speaker. Do
  not re-split by `video_id`: that gives other numbers.
* **Vocabulary.** The logit index is `classes.csv` (the ten ISO 639-1 codes sorted: ar, da, et, fa, fi, fr, hy, lv,
  nl, sv, as HEAR's `labelvocabulary.csv`). The bridge never sees labels anyway.
* **Not the 107-language task.** Only the development set's ten most frequent languages are used. A model trained
  for language identification on VoxLingua107's training set was trained for this very task: say so when you report
  it.
