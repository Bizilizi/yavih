# gunshot_triangulation — setup

## Obtain the data

Source: the dataset "Gunshots recorded in an open field using iPod Touch devices" (Cooper and Shaw, Montana State
University, 2020; Dryad dataset `10.5061/dryad.wm37pvmkc`), whose files Zenodo record 3997406 serves
(https://zenodo.org/records/3997406). No account or agreement. Four raw recordings, one per iPod Touch, each one long
48 kHz mono 16-bit wav, plus `readme.txt` (device positions, firearm table, licence) and the authors' MATLAB onset
finder `create_data.m`. The md5s are Zenodo's listing, and for the wavs also the ones HEAR 2021's
`gunshot_triangulation` task pins.

The task and its splits are HEAR 2021's: its build of the task is Zenodo record 6332517
(https://zenodo.org/records/6332517), `hear2021-gunshot_triangulation-v1.0-full-48000.tar.gz`, whose fold files the
manifest is frozen from (8 MB, downloaded with the recordings).

Licence: **CC0 1.0** for the recordings ("the author has waived all copyright and related or neighboring rights",
readme.txt); **CC BY 4.0** for HEAR's build.

| file | record | bytes | md5 | sha256 |
|---|---|---|---|---|
| `mic1raw.wav` | 3997406 | 202 129 486 | `e2f4acad742278c973e9c190fee03b5f` | `ae1b102e15d074d4644dbee35a8529060a9ea906fdd0f985bc11eb4473e2f265` |
| `mic2raw16b.wav` | 3997406 | 195 392 590 | `184d888f457f331f592eeb4ee5fa12e2` | `04c7d0e6a78cea9e8930582bb677bb3f9f2e1096dbfbca0dd747b89e8424e723` |
| `mic3raw.wav` | 3997406 | 181 655 630 | `db2ffa4fdf8b42b98c208670f4578b4b` | `e20e3610972ea17bdd555e10ce5602ccd61c0b8f290c8e6eb24fb0622f8d718e` |
| `mic4raw.wav` | 3997406 | 172 189 774 | `571da84eecf397bf0356a24400769ced` | `3ed11574a456958d8f25afdf317abe7b81006fee416f3a47b06b75d679ae087b` |
| `readme.txt` | 3997406 | 4 084 | `0c061fd38e0198cfc7f8527a52b257f7` | `ae4669742a141b073cc60957bfa5dbe27eb8b1e7f72499eb63fc8df0a88dfd7b` |
| `create_data.m` | 3997406 | 1 918 | `5ad472c8923c97ae530a1ba66eb658b7` | `66ce9cba8d598406707e22bcec7ee266aff56b99e97a127c413d6c5762ee3bba` |
| `hear2021-gunshot_triangulation-v1.0-full-48000.tar.gz` | 6332517 | 8 065 368 | `44da3ab63bd0eb24fcbb93fe70495c12` | `b0f20608b398c3d4d3e14329b5a453bc838909888eac131ecd170deba505b651` |

```bash
yavih bench prepare gunshot_triangulation       # lists the prepare steps
yavih bench prepare gunshot_triangulation 01    # root = $(yavih config get gunshot_triangulation.media_root); ROOT=/path overrides
#   curl https://zenodo.org/records/3997406/files/<name>?download=1 -> $ROOT/raw/<name>   (the four wavs, readme.txt, create_data.m)
#   curl https://zenodo.org/records/6332517/files/hear2021-gunshot_triangulation-v1.0-full-48000.tar.gz?download=1 -> $ROOT/hear/
#   each file checked against the md5 and sha256 above
yavih bench prepare gunshot_triangulation 02    # cut the 88 clips into $ROOT/clips/ (HEAR's segmentation; checked against HEAR's clips)
yavih bench prepare gunshot_triangulation 03    # re-derive the manifest (--check) and yavih bench verify
```

* Size: 0.76 GB to download; the 88 clips step 02 writes are 12 675 872 B (`budget.media_gb: 0.013`). Keep the raw
  recordings: step 02 re-cuts from them. About 0.77 GB in all.
* Step 02 runs HEAR's own segmentation (copied into `hear_split.py`): each recording aligned at its fixed offset, the
  22 shot onsets found on microphone 1, a 1.5 s clip cut from 1/8 s before each onset out of all four recordings. It
  refuses onsets other than the pinned ones (`hear_split.SHOT_ONSETS`) and clips whose samples differ from the pinned
  digest (`source.sha256["clips.pcm.sha256"]`), and compares every clip with HEAR's published one (all 88 equal,
  sample for sample). It needs about 1.5 GB of memory and fifteen seconds.
* Zenodo rate-limits: after a few requests from one address in a short time it answers `403 Forbidden`. Step 01
  makes seven requests; if one gets a 403, wait and rerun it (files already present with the right sha256 are
  skipped), or fetch the same Zenodo URLs from a machine with another network address and put the files where the
  step writes them. These two Zenodo records are the only source: never take a copy hosted elsewhere.
* Data root: `media_root` defaults to `${data.root}/gunshot_triangulation`. Elsewhere set
  `YAVIH_DATA__GUNSHOT_TRIANGULATION__MEDIA_ROOT=/path/to/gunshot_triangulation` or, in `~/.config/yavih/config.toml`:

```toml
[data.gunshot_triangulation]
media_root = "/path/to/datasets/gunshot_triangulation"
```

## Dependencies

None to install (`external: []`). The evaluation is copied into the folder (rung 2 of the contributing guide: the
official code of the suite that defined the task, not usable as a wheel):

* scorer: hear-eval-kit (https://github.com/hearbenchmark/hear-eval-kit @ `855964977238e89dfc76394aa11c37010edb6f20`,
  tag v2021.1.3, Apache-2.0) `heareval/score.py` (`Top1Accuracy`) and `heareval/predictions/task_predictions.py`
  (`aggregate_test_results`, `data_splits_from_folds`) -> `hear_score.py`, called by `eval.py` (`heareval` pins
  `numpy==1.19.2` and TensorFlow, and its `score.py` imports torch, `sed_eval` and `dcase_util`);
* procedure (segmentation, labels, folds): hear-preprocess (https://github.com/hearbenchmark/hear-preprocess @
  `610d864b2c0f7064eaeced98ee8992d3914d58f1`, v2021.1.1, Apache-2.0)
  `hearpreprocess/secrettasks/hearsecrettasks/gunshot_triangulation.py` (task config, `GenerateTrainDataset`,
  `ExtractMetadata`) and `hearpreprocess/pipeline.py` (file stem, `split_k_folds`) -> `hear_split.py`, called by
  `prepare/02_segment.py` and `make_manifest.py` (prepare time only; `hearpreprocess` needs luigi, librosa and numba);
* readout: this folder's scorer `gunshot_triangulation` (`eval.py` `SCORER`): yavih's core `clf` attentive probe
  and driver, trained with HEAR's schedule (one full-batch step per epoch, up to 500 epochs,
  patience 60 epochs (HEAR's 20 validation checks, one every third epoch)) at lr 1e-4 (hear-eval-kit
  `heareval/predictions/task_predictions.py` `PARAM_GRID`); HEAR's own MLP and its lr and depth grid search are not
  used, so the numbers are close to HEAR's, not identical.

Prepare-time tools: `curl`, `md5sum`, `sha256sum`, and a python with `numpy` and `soundfile` for steps 02 and 03
(the yavih `[media]` extra has them). The bridge decodes with its own stack (the template uses `soundfile`).

## Input contract

One stream, `audio` (`kind: audio`, `layout: dir`, manifest column `rel_path` = `clips/<clip_id>.wav` under
`media_root`). Per row the reader hands over a `RawStream` over the stored clip, byte for byte (`path`, `bytes()`,
`open()`): RIFF PCM_16, 48 kHz, mono, exactly 72 000 samples (1.5 s), the raw recording's own samples as step 02 cut
them. Nothing is decoded, resampled, trimmed, padded or normalized, and no statistic is computed.

* Guaranteed `info` keys: `duration_s` (1.5), `sample_rate` (48000), `n_samples` (72000), `channels` (1),
  `container` (`wav`), `bytes` (144 044), from the site census
  (`$YAVIH_HOME/media_info/gunshot_triangulation-<manifest_hash12>.jsonl.gz`) or a live header probe.
* Facts (`meta["facts"]`): none. `protocol.clip_seconds` is 1.5, a fact about the media.
* Materialization: none beyond the cut of step 02, which is HEAR's own construction of the task's clips and equals
  HEAR's published clips sample for sample. HEAR's preprocessing then trims or zero-pads every clip to 1.5 s (a
  no-op here) and resamples it to the model's rate; here the bridge resamples, and declares it.
* Folds: each manifest `split` value `fold00` … `fold06` is read as its own split (one firearm each: 12 rows, fold04
  16); features must not depend on the fold or the batch.
* The bridge decides and declares in `describe()["input"]["audio"]` (recorded with every number): the temporal
  rule (`full` with `max_s` and `pad_to_s` = HEAR's trim and zero-pad, or padding to the model's window), the
  resampler and target rate, the front end, the normalization constants with their source, and the decoder. It
  reports per clip `used = {"audio": {"samples": [[lo, hi]], "pad": [left, right]}}` in native-rate samples.

```yaml
handed_over:
  audio: "the 1.5 s clip prepare step 02 cuts from the raw recording (RIFF PCM_16, 48 kHz, mono, 72 000 samples: the recording's own samples, equal to HEAR's published clip); nothing decoded, resampled, trimmed or padded"
info:
  audio: [duration_s, sample_rate, n_samples, channels, container, bytes]
facts: []
materialize: null
```

## Output contract

`[N, D]` per clip, `N` and `D` fixed for every row of every fold (`shape: fixed`); `dtype` float16 or float32.
Scorer `gunshot_triangulation` (family `clf`) needs no positions (`requires.pos: []`, `requires.streams: []`), so
`pos_mode: none` is fine; a bridge that keeps time × frequency tokens may write `per_sample` pos in media coordinates
(`t` = token centre / `duration_s`, `-1` for a token centred in padding the bridge added; `y = x = -1` for audio). No
spatial targets (`target_frame: null`). What validate checks on every member: the reported audio ranges lie inside
`[0, n_samples]` (`E_TIMES_OUT_OF_MEDIA`), they and the padding equal the declared rule evaluated on the row's
`info` within one sample (`E_RULE_MISMATCH`; a `custom` rule is a legitimate opt-out, noted as `N_RULE_CUSTOM`),
canaries re-encoded in another batch composition agree within `1e-5` rel-L2 (`E_BATCH_INVARIANCE`), pos in
`[0, 1] ∪ {-1}`. Eligibility is `clf`'s default. Each fold's probe trains on the six other folds with HEAR's
schedule (one full-batch step per epoch, up to 500 epochs, patience 60 epochs (HEAR's 20 validation checks, one
every third epoch)) at lr 1e-4 and chooses its epoch by loss on one whole firearm of them
(`protocol.holdout_groups: [firearm_id]`).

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
yavih bench prepare gunshot_triangulation 02                # the 88 clips, checked against the pinned digest and HEAR's clips
yavih bench prepare gunshot_triangulation 03                # make_manifest.py --check + bench verify
yavih bench verify gunshot_triangulation --census --json    # writes the media-info table once per site
```

No derived files. Success: step 02 prints `all 88 clips equal HEAR's published clips sample for sample` and
`=== OK: 88 clips in <root>/clips ===`; step 03 prints `--check: manifest.csv identical … classes.csv identical`
and `bench verify` reports `status verified`, every fold present (12 rows each, fold04 16), and a decode sample with
no failure; with `--json`, `labels_ok`, `manifest_sha_ok` and `curation_invariants_ok` are true.

Then `yavih bridge check <bridge.py> --bench gunshot_triangulation --out gunshot_triangulation.profile.json` must
report `invariance.rerun_bit_identical: true`, `batch_rel_l2` and `order_rel_l2` ≤ `1e-5`, and
`rules_checked: {audio: {temporal: "full"}}` (or your declared rule).

## Gotchas

* **The answer is in the file name.** `clip_id` and the clip's name start with the microphone (`mic3_shot12_fid4`
  was recorded by microphone 3). A bridge must read the audio only: never the name or the path (`bridge check`
  scrambles `clip_id`; it cannot catch a bridge that parses the path).
* **Level is a cue, keep it as the model would.** Nothing is normalized: median clip RMS falls from mic1 (0.126,
  downrange near the target) through mic2 (0.084) and mic3 (0.078) to mic4 (0.062, behind the shooter), with
  overlapping ranges, and every clip reaches full scale (the shots clip all four recorders). Per-clip loudness or
  peak normalization is allowed only when it IS the model's documented recipe (declare it in `norm`).
* **The folds are firearms.** Fold `k` holds every clip of one firearm, so each probe names positions for a gun it
  never heard in training. Do not re-split by clip or shot: that gives other numbers.
* **48 kHz, 1.5 s.** Resample per clip to the model's rate and declare the resampler (HEAR used SoX, `soxr`). A model
  with a longer window pads as its own recipe pads short audio (declare `pad_to_s`), never to the batch maximum. The
  clips are cut at the same aligned position on all four recordings, 0.125 s before microphone 1's onset (HEAR's
  cut). Where the shot starts (first sample with |x| >= 0.8): the pistols' shots (firearms 1-4) within 1 ms of
  0.125 s on all four microphones; the rifles' (firearms 5-7) at 0.125 s on mic1, 0.153-0.155 s on mic2,
  0.176-0.184 s on mic3 and 0.185-0.192 s on mic4, so in the three rifle folds the onset's position alone separates
  the microphones. Timing is a cue of the cut: do not cut a window that drops the first 0.25 s.
* **Do not feed the raw recordings or HEAR's archive to the bridge.** The reader serves `clips/`; `raw/` and `hear/`
  are prepare-time inputs (HEAR's 48 kHz clips equal the staged ones anyway).
