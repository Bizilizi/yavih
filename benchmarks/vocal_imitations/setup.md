# vocal_imitations — setup

## Obtain the data

Source: the Vocal Imitation Set v1.1.3 on Zenodo (https://zenodo.org/records/1340763), the dataset's own record: one
archive, `VocalImitationSet_v1.1.3.zip`, 7 587 649 790 B, 14 550 members (the included and excluded vocal
imitations, the original Freesound recordings, the metadata). Pinned download:
`VocalImitationSet_v1.1.3.zip md5 386e7b1487fe0800ade4916c344086bc` (the md5 HEAR 2021 pinned and Zenodo lists). No
account or agreement needed. The task reads 5 601 of its wavs (the imitations the dataset marks `included`) and
`vocal_imitations.txt`.

Licence: **Creative Commons Attribution 4.0 International (CC BY 4.0)** (the Zenodo record); the reference recordings
are Freesound sounds, credited per file in the archive's `original_recordings_license.csv`. Attribute the dataset
when you share derived data.

```bash
yavih bench prepare vocal_imitations       # lists the prepare steps
yavih bench prepare vocal_imitations 01    # root = $(yavih config get vocal_imitations.media_root); ROOT=/path overrides
#   MODE=range (default): by HTTP range from https://zenodo.org/records/1340763/files/VocalImitationSet_v1.1.3.zip
#     the central directory (member names -> $ROOT/VocalImitationSet.members, sha256 9c26dffa…),
#     VocalImitationSet/vocal_imitations.txt -> $ROOT/vocal_imitations.txt (sha256 1d90e80b…),
#     the 5 601 members under VocalImitationSet/vocal_imitations/included/ in ONE request (2.4 GB, each CRC-32
#     checked) -> $ROOT/included/<class id>-<imitation id>.wav
#   MODE=zip: the whole archive -> $ROOT/VocalImitationSet_v1.1.3.zip (size and md5 checked), the same members
#     extracted from it; KEEP_ZIP=0 deletes it afterwards
yavih bench prepare vocal_imitations 02    # verify: 5 601 wavs, mono PCM_16 headers, the tree digest
yavih bench prepare vocal_imitations 03    # re-freeze (byte-identical) and yavih bench verify
```

* Size: 2.4 GB transferred in range mode (7.6 GB with `MODE=zip`); the 5 601 staged wavs are 3 375 981 228 B
  (`budget.media_gb: 3.376`). Range mode resumes from the first missing member when the transfer breaks.
* Zenodo limits the requests per address and answers 403 when they come too fast: range mode makes a handful of
  requests in all. A 403 at the first request means the address is throttled: wait, or run step 01 from another
  machine that shares the data root.
* Which wavs: the 5 601 files under `vocal_imitations/included/`, exactly HEAR 2021's `vocal_imitation` task (302
  reference sounds, 13 to 23 imitations each). The 5 642 imitations the dataset marks not included and the original
  recordings stay in the archive.
* HEAR's own build of the task is public and not needed: Zenodo record 6332517,
  `hear2021-vocal_imitation-v1.1.3-full-48000.tar.gz`, 2 410 984 799 B, md5 `7c78be4dc2e2375a63e05a3faa9bf0d5` (48 kHz,
  trimmed or padded to 11.26 s). Its fold files agree with the manifest: every one of the 5 601 clips is in the same
  fold with the same label. To re-check, put the archive at `<media_root>/hear/` (or point
  `YAVIH_VOCAL_IMITATIONS_HEAR_ARCHIVE` at it) and run
  `python "$(yavih bench path vocal_imitations)/make_manifest.py" --hear-archive <archive>` (exit 0: they agree; it
  also checks the md5) or the folder test `test_hear_archive_staged`.
* Data root: `media_root` defaults to `${data.root}/vocal_imitations`. Elsewhere set
  `YAVIH_DATA__VOCAL_IMITATIONS__MEDIA_ROOT=/path/to/vocal_imitations` or, in `~/.config/yavih/config.toml`:

```toml
[data.vocal_imitations]
media_root = "/path/to/datasets/vocal_imitations"
```

## Dependencies

None to install (`external: []`). The evaluation is HEAR 2021's, copied into the folder (rung 2 of the contributing
guide: the suite's official code, not usable as a wheel, since `heareval` pins `numpy==1.19.2` and TensorFlow and its
`score.py` imports torch, `sed_eval`, `dcase_util` and scikit-learn; `hearpreprocess` needs luigi and TensorFlow):

* scorer: hear-eval-kit (https://github.com/hearbenchmark/hear-eval-kit @ `855964977238e89dfc76394aa11c37010edb6f20`,
  tag v2021.1.3, Apache-2.0) `heareval/score.py` (`MeanAveragePrecision`, `Top1Accuracy`) and
  `heareval/predictions/task_predictions.py` (`aggregate_test_results`, `data_splits_from_folds`, the predictor's
  softmax) -> `hear_score.py`, called by `eval.py`; scikit-learn's `average_precision_score` (macro) is replaced by
  yavih's `average_precision`, tested equal to it in the folder tests;
* task and folds: hear-preprocess (https://github.com/hearbenchmark/hear-preprocess @
  `610d864b2c0f7064eaeced98ee8992d3914d58f1`, v2021.1.1, Apache-2.0)
  `hearpreprocess/secrettasks/hearsecrettasks/vocal_imitation.py` (`get_requires_metadata`: the included filter,
  the join, the label) and `hearpreprocess/pipeline.py` (`relpath_to_unique_filestem`, `split_k_folds`) ->
  `hear_split.py`, called by `make_manifest.py` (prepare time only);
* readout: yavih's core `clf` probe (no HEAR code: HEAR trains its own MLP with a grid search).

Prepare-time tools: a python with `numpy` and `soundfile` for steps 01 to 03 (the yavih `[media]` extra has them;
step 01 needs the standard library only), `sha256sum` and `xargs` for step 02. The bridge decodes with its own stack
(the template uses `soundfile`).

## Input contract

One stream, `audio` (`kind: audio`, `layout: dir`, manifest column `rel_path` =
`included/<clip_id>.wav` under `media_root`; step 01 renames each archive member
`VocalImitationSet/vocal_imitations/included/<class id><category path>-<imitation id>.wav` to its clip id
`<class id>-<imitation id>`, since a media path may not hold the spaces of the archive's names). Per row
the reader hands over a `RawStream` over the stored wav, byte for byte (`path`, `bytes()`, `open()`): RIFF PCM_16,
mono, at the rate it was recorded (48 kHz for 3 944 clips, 44.1 kHz for 1 456, 192 kHz for 197, 8 kHz for 4),
0.60 to 11.70 s long (6.0 s on average). Nothing is decoded, resampled, trimmed, padded or normalized, and no
statistic is computed.

* Guaranteed `info` keys: `duration_s`, `sample_rate` (8000, 44100, 48000 or 192000: per clip), `n_samples`,
  `channels` (1), `container` (`wav`), `bytes`, from the site census
  (`$YAVIH_HOME/media_info/vocal_imitations-<manifest_hash12>.jsonl.gz`) or a live header probe.
* Facts (`meta["facts"]`): none. `protocol.clip_seconds` is null: the clips have no common length.
* Materialization: none. HEAR's preprocessing trims or zero-pads every clip to 11.26 s at its stored rate, then
  resamples that copy with soxr straight to each rate it serves (16, 22.05, 32, 44.1 and 48 kHz; a model reads the
  copy at its own rate); here the bridge does both, and declares them (the template's default is HEAR's 11.26 s).
* Folds: each manifest `split` value `fold00` … `fold02` is read as its own split (1 867 rows each); features must
  not depend on the fold or the batch.
* The bridge decides and declares in `describe()["input"]["audio"]` (recorded with every number): the temporal
  rule (`full` with `max_s` and `pad_to_s` = HEAR's trim and zero-pad, `full` alone = the stored clip, `span` = a
  cut, `custom` = anything else such as repeat padding), the resampler and target rate, the front end, the
  normalization constants with their source, and the decoder. It reports per clip
  `used = {"audio": {"samples": [[lo, hi]], "pad": [left, right]}}` in native-rate samples.

```yaml
handed_over:
  audio: "the included imitation's wav exactly as stored (RIFF PCM_16, mono, 48 kHz for 3 944 clips, 44.1 kHz for 1 456, 192 kHz for 197, 8 kHz for 4; 0.60 to 11.70 s); nothing decoded, resampled, trimmed or padded"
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
`1e-5` rel-L2 (`E_BATCH_INVARIANCE`), pos in `[0, 1] ∪ {-1}`. Eligibility for `clf` is the default. The probe's
outputs are logits over the 302 classes; `eval.py` applies HEAR's softmax before the mAP.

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
yavih bench prepare vocal_imitations 02               # 5 601 wavs, headers, digest
yavih bench prepare vocal_imitations 03               # make_manifest.py (member list, vocal_imitations.txt, headers) + bench verify
yavih bench verify vocal_imitations --census --json   # writes the media-info table once per site
```

A tree that is already staged by step 01 (`<media_root>/included/` with the 5 601 wavs, `vocal_imitations.txt` and
`VocalImitationSet.members`; a shared read-only copy included): set `media_root` to it, skip step 01, and run step 02
and `yavih bench prepare vocal_imitations 03 -- --check`, which compare and write nothing into the data root or the
folder (the census and the data status go under `$YAVIH_HOME`). A copy unpacked from the archive by hand has the
archive's names, not this layout: put `VocalImitationSet_v1.1.3.zip` under the media root and run step 01 with
`MODE=zip` (it reuses an archive of the pinned size and md5 instead of downloading it).

No derived files, no prepare-time transform. Success: step 02 prints `OK: 5601 wavs, headers and audio digest
match`; step 03 prints `manifest.csv.gz unchanged`, 5 601 imitations of 302 reference sounds, folds 1 867 / 1 867 /
1 867 with seed `split_k_folds_retry_2`, and `bench verify` reports `status verified`, every fold present,
`decode sample ok=30 failed=0`; with `--json`, `labels_ok`, `manifest_sha_ok` and `curation_invariants_ok` are
true.

Then `yavih bridge check <bridge.py> --bench vocal_imitations --out vocal_imitations.profile.json` must report
`invariance.rerun_bit_identical: true`, `batch_rel_l2` and `order_rel_l2` ≤ `1e-5`, and
`rules_checked: {audio: {temporal: "full"}}` (or your declared rule).

## Gotchas

* **The sample rate varies per clip.** 48, 44.1, 192 or 8 kHz: resample each clip from its own
  `info["sample_rate"]` to the model's rate and declare the resampler (HEAR resampled with SoX, `soxr`). A bridge
  that assumes one rate passes every shape check and feeds 197 clips four times too slow.
* **The clips differ in length.** 0.60 to 11.70 s, 6.0 s on average; 8 clips are longer than HEAR's 11.26 s. A
  fixed-length model input pads most clips: pad every clip to the same length (HEAR: 11.26 s, the template's
  default), never to the longest clip of the batch (that fails batch invariance) and never with per-batch
  statistics.
* **The folds are HEAR's, not grouped by participant.** HEAR draws its three folds over files on purpose: 434 of the
  470 participant ids have imitations in more than one fold, so a model may partly recognise a voice. Do not re-split
  by `participant_id`: that gives other numbers.
* **Vocabulary.** The logit index is `classes.csv` (the 302 `reference_filename` values sorted, as HEAR's
  `labelvocabulary.csv`); the leading three digits of a name are the dataset's class id and the rest its AudioSet
  category path. The bridge never sees labels anyway.
* **Few rows per class.** Each fold's probe trains on about 12 imitations per class and selects on about one per
  class (a random 10 % of its training rows); a readout with many parameters per class overfits quickly.
