# beijing_opera — setup

## Obtain the data

Source: Zenodo record 1285212 (https://zenodo.org/records/1285212, DOI `10.5281/zenodo.1285212`), "Beijing Opera
Percussion Instrument Dataset 1.0", published by the dataset's authors (Tian, Srinivasamurthy, Sandler, Serra;
recorded at the Centre for Digital Music, Queen Mary University of London). One archive,
`beijing_opera_percussion_instrument_1.0.zip`, 33 024 594 B, md5 `51dc70d02a06b9d96befadf320a6996f` (as Zenodo lists
it, and as HEAR 2021's `beijing_opera` task pins it). No account or agreement.

Licence: **CC BY 4.0** (the Zenodo record): use, share and adapt with attribution. The archive's
`_readme_and_license.txt` (a Freesound pack export, uploader `ajaysm`) names CC BY 3.0 for each stroke: attribution
either way.

```bash
yavih bench prepare beijing_opera       # lists the prepare steps
yavih bench prepare beijing_opera 01    # root = $(yavih config get beijing_opera.media_root); ROOT=/path overrides
#   curl https://zenodo.org/records/1285212/files/beijing_opera_percussion_instrument_1.0.zip?download=1
#        -> $ROOT/beijing_opera_percussion_instrument_1.0.zip
#   md5    == 51dc70d02a06b9d96befadf320a6996f
#   sha256 == c92f92e516bd8b5fa0234b6bd61c7b4edf88c0f4e15d01bc7e3ae89ba1d52d42
#   unpack beijing_opera_percussion_instrument_1.0/ (236 wavs + _readme_and_license.txt)
yavih bench prepare beijing_opera 02    # verify: every unpacked file against the archive's size and CRC, the wav headers, the tree digest
yavih bench prepare beijing_opera 03    # re-derive the manifest (--check) and yavih bench verify
```

* Size: the archive is 0.03 GB; the 236 unpacked wavs are 69 359 512 B (`budget.media_gb: 0.069`). Keep the archive
  next to them: `make_manifest.py` reads its file list. About 0.1 GB in all.
* Zenodo rate-limits: after a few requests from one address in a short time it answers `403 Forbidden`. Step 01
  makes one request; if it gets a 403, wait and rerun it, or fetch the same Zenodo URL from a machine with another
  network address and put the file at `$ROOT/beijing_opera_percussion_instrument_1.0.zip`: step 01 then checks its
  md5 and sha256 and skips the download. This Zenodo record is the only source: never take a copy hosted elsewhere
  (the Freesound pack and mteb's Hugging Face copy are other packagings).
* HEAR's own build of the task is public and not needed: Zenodo record 6332517,
  `hear2021-beijing_opera-v1.0-hear2021-full-48000.tar.gz`, 36 433 633 B, md5 `33421c23e26151fe93ef6b312f87c8ec`
  (the strokes trimmed or padded to 4.77 s and resampled to 48 kHz, with HEAR's fold files). Its fold files agree with
  the manifest: all 236 clips are in the same fold with the same class. To re-check, put the archive at
  `<media_root>/hear/` and run `python "$(yavih bench path beijing_opera)/make_manifest.py" --hear-archive <archive>`
  (exit 0: they agree; it also checks the md5) or the folder test `test_hear_archive_staged`. Do not feed its 48 kHz
  wavs to the bridge: the benchmark reads the authors' 44.1 kHz originals.
* Data root: `media_root` defaults to `${data.root}/beijing_opera`. Elsewhere set
  `YAVIH_DATA__BEIJING_OPERA__MEDIA_ROOT=/path/to/beijing_opera` or, in `~/.config/yavih/config.toml`:

```toml
[data.beijing_opera]
media_root = "/path/to/datasets/beijing_opera"
```

## Dependencies

None to install (`external: []`). The evaluation is copied into the folder (rung 2 of the contributing guide: the
official code of the suite that defines the task, not usable as a wheel):

* scorer: hear-eval-kit (https://github.com/hearbenchmark/hear-eval-kit @
  `855964977238e89dfc76394aa11c37010edb6f20`, tag v2021.1.3, Apache-2.0) `heareval/score.py` (`Top1Accuracy`) and
  `heareval/predictions/task_predictions.py` (`aggregate_test_results`, `data_splits_from_folds`) -> `hear_score.py`,
  called by `eval.py` (`heareval` pins `numpy==1.19.2` and TensorFlow, and its `score.py` imports torch, `sed_eval`
  and `dcase_util`);
* labels and folds: hear-preprocess (https://github.com/hearbenchmark/hear-preprocess @
  `610d864b2c0f7064eaeced98ee8992d3914d58f1`, v2021.1.1, Apache-2.0)
  `hearpreprocess/secrettasks/hearsecrettasks/beijing_opera.py` (task config, label) and `hearpreprocess/pipeline.py`
  (file stem, `split_k_folds`) -> `hear_split.py`, called by `make_manifest.py` (prepare time only);
* readout: the folder scorer `beijing_opera` (`eval.py` `SCORER`): yavih's core `clf` probe (attentive head,
  `ce`, core fold driver) with the folder's training block `TRAIN`: batches of 32, up to 100 epochs, early stopping
  with patience 20, lr 1e-4, no lr grid (no HEAR code: HEAR trains its own MLP with a grid search; the core `clf`
  block is one gradient step per epoch on a fold's ~170 fitted rows).

Prepare-time tools: `curl`, `md5sum`, `sha256sum`, and a python: the steps run the `python` on `PATH`, or the
interpreter named by `PY` (`PY=/path/to/python yavih bench prepare beijing_opera 03`). Step 01 needs the standard
library only, step 02 `soundfile`, step 03 `yavih`, `numpy` and `soundfile`: the environment yavih is installed in,
with its `[media]` extra, has all of them. The bridge decodes with its own stack (the template uses `soundfile`).

## Input contract

One stream, `audio` (`kind: audio`, `layout: dir`, manifest column `rel_path` =
`beijing_opera_percussion_instrument_1.0/<clip_id>.wav` under `media_root`). Per row the reader hands over a
`RawStream` over the stored wav, byte for byte (`path`, `bytes()`, `open()`): RIFF, 32-bit IEEE float samples
(`subtype` FLOAT), 44.1 kHz, mono, one percussion stroke of 0.07 to 8.94 s (median 1.2 s). Nothing is decoded,
resampled, trimmed, padded or normalized, and no statistic is computed.

* Guaranteed `info` keys: `duration_s` (0.07 to 8.94), `sample_rate` (44100), `n_samples`, `channels` (1),
  `container` (`wav`), `bytes`, from the site census (`$YAVIH_HOME/media_info/beijing_opera-<manifest_hash12>.jsonl.gz`)
  or a live header probe.
* Facts (`meta["facts"]`): none. `protocol.clip_seconds` is null: the strokes have no common length.
* Materialization: none. HEAR's preprocessing trims or zero-pads every stroke to 4.77 s and resamples it to the
  model's rate; here the bridge does both, and declares it (the template's temporal rule is HEAR's).
* Folds: each manifest `split` value `fold00` … `fold04` is read as its own split (48 / 47 / 47 / 47 / 47 rows);
  features must not depend on the fold or the batch.
* The bridge decides and declares in `describe()["input"]["audio"]` (recorded with every number): the temporal
  rule (`full` with `max_s` and `pad_to_s` = HEAR's trim and zero-pad, `full` alone = the stored clip, `span` = a
  cut, `custom` = anything else such as looping a short stroke), the resampler and target rate, the front end, the
  normalization constants with their source, and the decoder. It reports per clip
  `used = {"audio": {"samples": [[lo, hi]], "pad": [left, right]}}` in native-rate samples.

```yaml
handed_over:
  audio: "the stroke's wav exactly as stored (RIFF 32-bit float, 44.1 kHz, mono, 0.07 to 8.94 s); nothing decoded, resampled, trimmed or padded"
info:
  audio: [duration_s, sample_rate, n_samples, channels, container, bytes]
facts: []
materialize: null
```

## Output contract

`[N, D]` per clip, `N` and `D` fixed for every row of every fold (`shape: fixed`); `dtype` float16 or float32. The
scorer `beijing_opera` (the core `clf` probe) needs no positions (`requires.pos: []`, `requires.streams: []`), so
`pos_mode: none` is fine; a bridge that keeps time × frequency tokens may write `per_sample` pos in media
coordinates (`t` = token centre / `duration_s`, `-1` for a token centred in padding the bridge added; `y = x = -1`
for audio). No spatial targets (`target_frame: null`). What validate checks on every member: the reported audio
ranges lie inside `[0, n_samples]` (`E_TIMES_OUT_OF_MEDIA`), they and the padding equal the declared rule evaluated
on the row's `info` within one sample (`E_RULE_MISMATCH`; a `custom` rule is a legitimate opt-out, noted as
`N_RULE_CUSTOM`), canaries re-encoded in another batch composition agree within `1e-5` rel-L2
(`E_BATCH_INVARIANCE`), pos in `[0, 1] ∪ {-1}`. Eligibility for `clf` is the default.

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
yavih bench prepare beijing_opera 02                # 236 wavs + the readme vs the archive, headers, digest
yavih bench prepare beijing_opera 03                # make_manifest.py --check + bench verify
yavih bench verify beijing_opera --census --json    # writes the media-info table once per site
```

No derived files, no prepare-time transform. Success: step 02 prints `=== OK: 236 wavs and the readme match the
archive; headers and the audio digest match ===`; step 03 prints `--check: manifest.csv identical … classes.csv
identical` and `bench verify` reports `status verified`, every fold present (48 / 47 / 47 / 47 / 47), and a read and
decode sample with no failure; with `--json`, `labels_ok`, `manifest_sha_ok` and `curation_invariants_ok` are true.

Then `yavih bridge check <bridge.py> --bench beijing_opera --out beijing_opera.profile.json` must report
`invariance.rerun_bit_identical: true`, `batch_rel_l2` and `order_rel_l2` ≤ `1e-5`, and
`rules_checked: {audio: {temporal: "full"}}` (or your declared rule).

## Gotchas

* **The answer is in the file name.** `clip_id` and the wav's name end in the instrument class
  (`222361__ajaysm__xiaoluo-65.wav` is a small-gong stroke). A bridge must read the audio only: never the name or
  the path (`bridge check` scrambles `clip_id`; it cannot catch a bridge that parses the path).
* **Very short strokes, fixed `N`.** Half of the strokes are under 1.2 s and every `bangu` stroke is under 0.6 s (the
  shortest is 0.07 s, about 3 000 samples). Pad every clip to the same length (HEAR's 4.77 s by default) so `N` is
  fixed; never pad to the batch maximum, and do not loop, stretch or centre-crop a stroke unless that is the model's
  documented recipe (then declare it). A front end with a window longer than the stroke must still return the same
  `N`.
* **Zero padding and `E_DEAD_ROWS`.** Every token a bridge computes only over padding is the same in every stroke
  that short. With the default 4.77 s rule a frame-wise model passes `yavih features validate` on the full folds,
  because each fold holds a stroke longer than 4.77 s (checked with a frame-wise bridge), and each fold's smoke rows
  include one. A window longer than that (e.g. 10 s, where the longest stroke is 8.94 s) leaves token positions that
  are padding in every stroke, and validate reports them as `E_DEAD_ROWS`: waive them with
  `describe()["waive"] = {"E_DEAD_ROWS": "<reason>"}` only when the dead positions are exactly the padded ones. Any
  other dead position is a bridge bug.
* **Length is a cue the protocol keeps.** A classifier on the stroke's duration alone scores about 0.51 here. Zero
  padding to a fixed length (HEAR's) leaves that cue in the input, as in HEAR; never add `duration_s` or a padding
  mask to the features yourself.
* **44.1 kHz, 32-bit float.** Resample per clip to the model's rate and declare the resampler (HEAR used SoX,
  `soxr`). Read the samples as float32: they already lie in [-1, 1].
* **Level differs by instrument** (median peak 0.13 for `daluo`, 0.88 for `bangu`). Per-clip loudness or peak
  normalization is allowed only when it IS the model's documented recipe (declare it in `norm`).
* **Two strokes are the same audio.** The archive stores identical samples (in two files with different headers)
  for `222217__ajaysm__daluo-30` and `222218__ajaysm__daluo-31`, `fold03` rows 28 and 29. Any deterministic bridge
  writes identical features for them, 2 of 47 = 4.3 %, above validate's 1 % limit, so `yavih features validate`
  reports `E_DUPLICATE_CLIPS` naming rows `[28, 29]` of `fold03`. `bridge_template.py` carries the waiver in
  `describe()["waive"]` (recorded with every number); keep it. A message naming any other row means the bridge
  ignores its input. HEAR keeps and scores both strokes.
* **The folds are HEAR's, drawn over files.** One player and the same two or three instruments per class are in
  every fold. Do not re-split: that gives other numbers.
