# ucf101 — setup

## Obtain the data

Source: the official UCF101 page, https://www.crcv.ucf.edu/data/UCF101.php (UCF Center for Research in Computer
Vision). Pinned revision: `UCF101.rar (2012-11-21) + UCF101TrainTestSplits-RecognitionTask.zip (2013-10-18)`.
No account, no agreement (`obtain.tier: auto`). The page states no licence ("© Copyright 2011 CRCV"): the clips are
cut from YouTube videos and are distributed for research; cite the technical report.

| file | URL | bytes | sha256 |
|---|---|---|---|
| `UCF101.rar` | `https://www.crcv.ucf.edu/data/UCF101/UCF101.rar` | 6 932 971 618 | `ca8dfadb4c891cb11316f94d52b6b0ac2a11994e67a0cae227180cd160bd8e55` |
| `UCF101TrainTestSplits-RecognitionTask.zip` | `https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip` | 113 943 | `5c0d1a53b8ed364a2ac830a73f405e51bece7d98ce1254fd19ed4a36b224bd27` |

Use the **recognition** split archive, not the detection one (`UCF101TrainTestSplits-DetectionTask.zip`, the
24-class UCF101-24 boxes) the same page links next to it.

```bash
yavih bench prepare ucf101                    # lists the prepare steps
yavih bench prepare ucf101 01                 # download both archives into the media root, check sizes + sha256
CONNECTIONS=4 yavih bench prepare ucf101 01   # the same, the RAR as 4 parallel byte ranges
yavih bench prepare ucf101 02                 # unpack ucfTrainTestlist/ and UCF-101/ (13 320 avi), check the count and the tree digest
KEEP_ARCHIVE=0 yavih bench prepare ucf101 02  # the same, then delete the RAR
yavih bench prepare ucf101 03                 # make_manifest.py --check with presence, then bench verify --census
```

* Disk: 6.9 GB for the RAR, 7.2 GB once extracted (13 320 avi, 7 193 326 396 B; `budget.media_gb: 7.19`); about
  14 GB while both exist. The RAR can be deleted after step 02 (`KEEP_ARCHIVE=0`).
* Time: the download ran at about 20 MB/s here (six minutes); extraction takes a few minutes; the tree digest of
  step 02 reads every file once (`VERIFY_DIGEST=0` skips it), about four minutes on network storage.
* RAR extractor: step 02 uses the first of `unrar`, `bsdtar` (libarchive) or `7z` on `PATH`. If none is installed,
  install one: `apt-get install unrar` or `apt-get install libarchive-tools` (`bsdtar`); `conda install -c
  conda-forge libarchive` brings `bsdtar` without root. `7z` unpacks this archive only with its RAR codec (on Debian
  and Ubuntu `p7zip-full` together with `p7zip-rar`); without it `7z` fails with `Unsupported Method` on every clip
  and leaves empty files, which step 02 does not count as extracted.
* Data root: `media_root` defaults to `${data.root}/ucf101`. Elsewhere set
  `YAVIH_DATA__UCF101__MEDIA_ROOT=/path/to/ucf101` (or `ROOT=...` for steps 01 and 02 only), or, in
  `~/.config/yavih/config.toml`:

```toml
[data.ucf101]
media_root = "/path/to/datasets/ucf101"
```

Staged layout: `<media_root>/UCF-101/<Class>/v_<Class>_g<GG>_c<CC>.avi` (101 class directories) next to
`<media_root>/ucfTrainTestlist/` (`classInd.txt`, `trainlist0{1,2,3}.txt`, `testlist0{1,2,3}.txt`).

A tree that is already staged in this layout, a shared read-only copy included: set `media_root` to it, skip steps
01 and 02 and run step 03 alone. Step 03 only reads the data root; what it writes (the census, the data status)
goes under `$YAVIH_HOME`.

## Dependencies

None. UCF101 uses no original-author code (`external: []`): the authors publish the split lists and ask for
accuracy over the three splits, no scorer. Per part of the evaluation:

* scorer: top-1 accuracy per split, averaged over the three official splits, is yavih's core `acc_mean` over the
  core `acc` (argmax) of each split (rung 3: the quantity SEVERE computes as Video@1 top-1, fmthoker/SEVERE-BENCHMARK
  @ `2f99365c446d2721261dc56d91c4fb469f042cbb`, `action_recognition/linear_eval.py` `run_phase` with `utils/metrics_utils.py` `accuracy`, on split 1). Nothing is
  copied: the core metric is the same quantity.
* procedure: the three official (train, test) pairs. The folder's `eval.py` scorer `ucf101` is the core `clf`
  scorer (`family: clf`) with one change: its driver trains and scores the three official pairs (split k tests one
  group block and trains on the three others, `g22_25` always trains) instead of holding out every fold. Its code is
  `yavih.readouts.clf._run_folds` with the fold loop replaced; `testing.py` is its synthetic stand-in.
* selection rows: `protocol.holdout_groups: [label, group]`. One (class, group) pair is one source video; each
  split's probe sets aside whole videos of its training list (about 10 % of the clips, seeded) and chooses its epoch
  on them, so no selection clip shares a video with a fitted clip. `probe_fit.json` records the group counts. Needs
  yavih core 1.2.
* readout: the core `clf` attentive probe and its pinned schedule, fitted three times (no folder code). SEVERE's
  linear evaluation (a linear layer, Adam 0.01, 10 epochs, 10 training clips per video) and AV-SUPERB's linear head
  are not reproduced; `metrics.notes` names the differences.

Prepare-time tools: `curl`, `sha256sum`, `find`, a RAR extractor (above); `make_manifest.py` and the zip step need
only Python and yavih. The model env needs no yavih decoder once the census exists (`yavih bench verify ucf101
--census`); the bridge decodes with its own stack (the template uses yavih's PyAV helpers, the `[media]` extra,
which reads Xvid avi).

## Input contract

One stream, `video` (`kind: video`, `layout: dir`, manifest column `rel_media` = `UCF-101/<Class>/<clip_id>.avi`
under `media_root`). Per row the reader hands over a `RawStream` over the stored avi, byte for byte (`path`,
`bytes()`, `open()`): Xvid MPEG-4 Part 2, 320 x 240 except 4 clips at 400 x 226 (`PommelHorse` group 5),
1.07-71.04 s (median 6.48 s), 29 to 1 776 frames, at the clip's own rate: 25 fps for 10 810 clips, 29.97 for 2 502,
29.92 for 8. 6 837 clips (of 51 classes) also carry an mp3 track (44.1 kHz); the stream is `video` and the template
reads only the video track. Nothing is decoded, cut, re-timed, resized or cropped, and no statistic is computed.

* Guaranteed `info` keys: `duration_s`, `fps`, `n_frames`, `width`, `height`, `container` (`avi`), `bytes`, from the
  site census (`$YAVIH_HOME/media_info/ucf101-<manifest_hash12>.jsonl.gz`) or a live header probe.
* Facts (`meta["facts"]`): none. The manifest's `group` (1-25) never reaches the bridge.
* Materialization: none. Every clip is one trimmed action; the label applies to the whole file.
* The bridge decides and declares in `describe()["input"]["video"]` (recorded with every number): the temporal rule
  (which frames, how many, at which times), the resize and crop, the interpolation, the normalisation constants with
  their source, the decoder. It reports per clip `used = {"video": {"times": [pts of the frames fed]}}` in media
  seconds. The template's defaults are SEVERE's evaluation clip: 16 frames at 16 Hz (a 1.0-s clip) centred in the
  video, short side 128, centre crop 112, ImageNet mean and std.

```yaml
handed_over:
  video: "the UCF101 avi exactly as stored (Xvid MPEG-4 Part 2, 320 x 240 except 4 clips at 400 x 226, 1.07-71.04 s (median 6.48 s), 29 to 1 776 frames, at the clip's own rate: 25 fps for 10 810 clips, 29.97 for 2 502, 29.92 for 8; an mp3 track on 6 837 clips), byte for byte; nothing decoded, cut, re-timed, resized or cropped"
info:
  video: [duration_s, fps, n_frames, width, height, container, bytes]
facts: []
materialize: null
```

## Output contract

`[N, D]` per clip, `N` and `D` fixed for every row of every block (`shape: fixed`); `dtype` float16 or float32. Every
clip is extracted once and the three splits' probes read the same features. The `clf` probe needs no positions
(`requires.pos: []`, `requires.streams: []`), so `pos_mode: none` with pooled features is fine; a bridge that keeps
tokens may write `per_sample` pos in media coordinates (`t` = token time / `duration_s` of the stored clip; `(y, x)` =
fractions of the original frame inside the declared crop). No spatial targets (`target_frame: null`). What validate
checks on every member: the reported times lie inside `[0, duration_s]` (`E_TIMES_OUT_OF_MEDIA`) and equal the
declared rule evaluated on the row's `info` (`E_RULE_MISMATCH`; a `custom` rule is the opt-out, noted
`N_RULE_CUSTOM`), token centres inside the crop region, canaries re-encoded in another batch composition agree within
`1e-5` rel-L2 (`E_BATCH_INVARIANCE`), pos in `[0, 1] ∪ {-1}`. Eligibility is the `clf` default (always eligible for a
well-formed set).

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
yavih bench prepare ucf101 03              # make_manifest.py --check (presence) + bench verify --census
yavih bench verify ucf101 --json           # later checks
```

No derived files, no prepare-time transform. Success of step 03: `make_manifest.py` logs `--check: manifest.csv
identical ... classes.csv identical` and `missing per block 0`; `yavih bench verify ucf101` reports `status
verified`, `g01_07 present 3783/3783`, `g08_14 present 3734/3734`, `g15_21 present 3696/3696`, `g22_25 present
2107/2107`, a decode sample with no failure and the media-info table written; with `--json`, `labels_ok`,
`manifest_sha_ok` and `curation_invariants_ok` are true and `unknown_labels` is 0.

Then `yavih bridge check <bridge.py> --bench ucf101 --out ucf101.profile.json` must report
`invariance.rerun_bit_identical: true`, `batch_rel_l2` and `order_rel_l2` ≤ `1e-5`, and
`rules checked: video <rule> + spatial`.

## Gotchas

* **Folds are group blocks, not splits.** The manifest's `split` values `g01_07`, `g08_14`, `g15_21`, `g22_25` are
  the clips' groups; official split k tests the k-th block and trains on the other three, and `g22_25` is never
  tested. Extract every block (all are read); do not run the core `clf` scorer on them by hand, which would hold out
  `g22_25` too.
* **Groups are videos.** The clips of one group are cut from one long video, so neighbouring clips share scene and
  actor. A bridge must not cache or share anything across clips (`bridge check` invariance); a probe trained across
  groups is what the splits are for.
* **Frame rates differ per clip** (25 fps for 10 810 clips, 29.97 for 2 502, 29.92 for 8). A stride counted in frames
  covers a different span on each clip; the template states times in seconds (`fps` rule). Read `info["fps"]` and
  `duration_s` per clip, never assume 25 fps, and report the pts you fed.
* **Clip lengths vary 70-fold** (1.07 s to 71 s, median 6.5 s). SEVERE's 1.0-s centred clip sees a small part of a
  long clip; `{"rule": "uniform", "n": 16, "span": "full"}` covers the whole clip. Either is legal: use what your
  model was evaluated with and declare it.
* **AVI, Xvid, an mp3 track on half the clips.** Decode the video stream only; some decoders print warnings on the
  Xvid streams (packed B-frames) and still decode them. The reading is `v`: an `av` model would see audio on 51
  classes only, which is the AV-SUPERB / MVEB subset, another benchmark.
* **PyAV's frame pts are out of order on 2 105 clips.** These are packed-bitstream Xvid with B-frames (all of
  ApplyEyeMakeup, TableTennisShot, BoxingSpeedBag and HandstandPushups, ...). PyAV hands their frames out in display order, as
  ffmpeg and ffprobe do, but labels each frame with its packet's pts: 96, 98, 97, 100, 99, ... A pick by `frame.pts`
  (`yavih.media.decode.frames_at`) takes the wrong frames and fails `bridge check` with `E_RULE_MISMATCH`. The
  template's `frames_in_display_order` gives the k-th decoded frame the k-th smallest pts; a decoder of your own must
  do the same or read the pts as ffprobe does.
* **Not-coded frames on 224 clips** (29 classes, 902 frame slots in all). Their Xvid streams hold "not coded"
  frames: a frame slot whose packet carries a few bytes and decodes to no picture, while a player keeps showing the
  previous one (`v_GolfSwing_g22_c01`: 303 slots, the container's frame count `info["n_frames"]`, and 248 decoded
  frames). A pick among the decoded frames alone can land several slots away from the rule's time and fails
  validate with `E_RULE_MISMATCH`. The template's `frames_in_display_order` picks among the stream's frame slots
  (its packet pts), feeds the picture each slot shows (the last decoded one at or before it) and reports the slot's
  pts; a decoder of your own must do the same. Do not check it against ffmpeg's constant-rate output (`-vsync cfr` /
  `-fps_mode cfr`): ffmpeg also fills these slots, but not always with the previous picture (ffmpeg 4.4 differs at
  37 of the 55 not-coded slots of `v_GolfSwing_g22_c01`); the not-coded slots are the packets of a few bytes.
* **4 clips are 400 x 226** (`v_PommelHorse_g05_c01` to `c04`). Resize by the short side as the declared rule says;
  never assume 320 x 240.
* **Class name case.** `classInd.txt` and the directory say `HandstandPushups`, the files say `v_HandStandPushups_*`.
  The manifest takes both verbatim; nothing to do in the bridge, but do not "fix" a path.
* **No dataset or batch statistics.** Normalisation constants come from the model's pretraining recipe only
  (`norm.source`); per-batch normalisation fails `bridge check` batch invariance.
