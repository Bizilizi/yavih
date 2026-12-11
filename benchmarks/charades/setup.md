# charades — setup

## Obtain the data

Source: the official Charades release of the Allen Institute for AI, https://prior.allenai.org/projects/charades,
whose download links point to AI2's public bucket. Pinned revision: `Charades v1 (annotations of 2017-05-15 in Charades.zip; Charades_v1_480.zip), AI2 bucket, Last-Modified 2021-02-04`.
No account, no form (`obtain.tier: auto`). The licence (`license.txt` in `Charades.zip`) is AI2's licence for
non-commercial use: academic, non-profit and government research and evaluation; no commercial use, no publishing of
modified data, no distribution of the data to third parties.

| file | URL | bytes | sha256 |
|---|---|---|---|
| `Charades.zip` | `https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip` | 3 519 822 | `c616913ef79c2ddde06d9c562eae57bb8901d459d7568a0d27bf09cbf33ae866` |
| `Charades_v1_480.zip` | `https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip` | 16 339 546 533 | `6e8325ffe5d9247dc89cdb507f552927836b24c8565b691dee22e3828a8a73c7` |

`Charades.zip` holds the annotations (`Charades_v1_train.csv`, `Charades_v1_test.csv`, `Charades_v1_classes.txt`,
whose sha256s `make_manifest.py` pins), the official scorers and the licence; `Charades_v1_480.zip` holds the 9 848
videos scaled to 480 pixels on the longer side. The original-resolution `Charades_v1.zip` (58.8 GB) and the JPEG
frames `Charades_v1_rgb.tar` (80.9 GB) are not used.

```bash
yavih bench prepare charades                    # lists the prepare steps
yavih bench prepare charades 01                 # download both zips into the media root, check sizes + sha256
CONNECTIONS=4 yavih bench prepare charades 01   # the same, the video archive as 4 parallel byte ranges (faster)
yavih bench prepare charades 02                 # extract both zips (CRC-checked), check the annotation sha256s and the video count
yavih bench prepare charades 02 -- --delete-archive   # the same, then delete Charades_v1_480.zip
yavih bench prepare charades 03                 # make_manifest.py --check with presence, then bench verify --census
```

* Disk: 16.3 GB for the video archive and 16.6 GB once extracted (9 848 mp4, 16 588 858 990 B; `budget.media_gb`
  counts the 9 625 files the manifest reads); about 33 GB while both exist. The archive can be deleted after step 02
  (`--delete-archive`).
* Time: the download depends on the connection (3 to 15 MB/s on one connection here; `CONNECTIONS=4` helps); step 02
  inflates 16.6 GB in a few minutes.
* Data root: `media_root` defaults to `${data.root}/charades`. Elsewhere set
  `YAVIH_DATA__CHARADES__MEDIA_ROOT=/path/to/charades` (or `ROOT=...` for step 01, `-- --root ...` for step 02), or,
  in `~/.config/yavih/config.toml`:

```toml
[data.charades]
media_root = "/path/to/datasets/charades"
```

Staged layout: `<media_root>/Charades_v1_480/<id>.mp4` (one flat directory) next to `<media_root>/Charades/` (the
annotation files) and the two zips.

## Dependencies

None. Charades uses no original-author package (`external: []`). Per part of the evaluation:

* scorer: rung 2, the authors' `Charades_v1_classify.m` (MATLAB, "adapted from THUMOS15"), shipped inside
  `Charades.zip` (sha256 above; not a repository, so the zip is the pinned artefact). Its MAP is the unweighted mean
  over the 157 classes of the non-interpolated AP (precision summed at each positive's rank, divided by the number of
  positives) over the labelled test videos. yavih's core `map` (`yavih.metrics.classification`, the `clf` scorer)
  computes the same quantity, so nothing is copied into this folder; the two differ only where scores tie (the
  script ranks ties in file order, yavih scores a tie group at one threshold, as sklearn and SEVERE's `get_map` do);
* readout: the core `clf` attentive probe with a binary cross-entropy loss over the 157 classes (no folder code).
  No well-recognised project publishes a frozen-backbone readout on this population: SEVERE (Thoker et al., ECCV
  2022; https://github.com/fmthoker/SEVERE-BENCHMARK at `2f99365c446d2721261dc56d91c4fb469f042cbb`) fine-tunes end to
  end in PySlowFast on the same 7 811 / 1 814 videos, and VideoGLUE (Yuan et al.; `tensorflow/models`
  `official/projects/videoglue` at `8f3b2e48fff92a7fa8d504908b51a6eb51e868a0`) trains a frozen attention pooler on
  unreleased 6-fps clips. `metrics.notes` lists the differences.

Prepare-time tools: `curl`, `sha256sum` (step 01); step 02 and `make_manifest.py` need only Python and yavih. The
model env needs no yavih decoder once the census exists (`yavih bench verify charades --census`); the bridge decodes
with its own stack (the template uses yavih's PyAV helpers, the `[media]` extra).

## Input contract

One stream, `video` (`kind: video`, `layout: dir`, manifest column `rel_media` = `Charades_v1_480/<clip_id>.mp4`
under `media_root`). Per row the reader hands over a `RawStream` over the stored mp4, byte for byte (`path`,
`bytes()`, `open()`): h264 video with an AAC audio track; 480 pixels on the longer side, aspect and orientation kept: 480x270 for 4 189 videos, 270x480 for 1 898, 480x360 for 1 874, 360x480 for 749, 16 other shapes for 915; 2.37-194.39 s, median 30.6 s; 32 to 3 944 frames at the source's own rate, 6 to 120 fps, about 30 for most; the container duration is within 0.26 s of the official `length`. Nothing is decoded, cut, re-timed, resized or cropped, and no statistic is
computed.

* Guaranteed `info` keys: `duration_s`, `fps`, `n_frames`, `width`, `height`, `container` (`mp4`), `bytes`, from the
  site census (`$YAVIH_HOME/media_info/charades-<manifest_hash12>.jsonl.gz`) or a live header probe.
* Facts (`meta["facts"]`): none. The manifest's `length_s` (the official length) and `verified` never reach the
  bridge.
* Materialization: none. The labels are video-level: every action annotated anywhere in the video is a label of the
  whole file.
* The bridge decides and declares in `describe()["input"]["video"]` (recorded with every number): the temporal rule
  (which frames, how many, at which times), the resize and crop, the interpolation, the normalisation constants with
  their source, the decoder. It reports per clip `used = {"video": {"times": [pts of the frames fed]}}` in media
  seconds. The template's defaults: 16 frames spread uniformly over the whole video (the references cover the whole
  video too: VideoGLUE's 4 test clips, SEVERE's 10 views); short side 256, centre crop 224, pixels in [0, 1] are
  VideoGLUE's. VideoGLUE's single clip, 16 frames at 6 Hz from a 2.67 s centred window, is the commented alternative.

```yaml
handed_over:
  video: "the Charades 480p mp4 exactly as stored (h264 video with an AAC audio track; 480 pixels on the longer side, aspect and orientation kept: 480x270 for 4 189 videos, 270x480 for 1 898, 480x360 for 1 874, 360x480 for 749, 16 other shapes for 915; 2.37-194.39 s, median 30.6 s; 32 to 3 944 frames at the source's own rate, 6 to 120 fps, about 30 for most), byte for byte; nothing decoded, cut, re-timed, resized or cropped"
info:
  video: [duration_s, fps, n_frames, width, height, container, bytes]
facts: []
materialize: null
```

## Output contract

`[N, D]` per clip, `N` and `D` fixed for every row of both splits (`shape: fixed`); `dtype` float16 or float32.
The `clf` readout needs no positions (`requires.pos: []`, `requires.streams: []`), so `pos_mode: none` with pooled
features is fine; a bridge that keeps tokens may write `per_sample` pos in media coordinates (`t` = token time /
`duration_s` of the stored video; `(y, x)` = fractions of the original frame inside the declared crop). No spatial
targets (`target_frame: null`). What validate checks on every member: the reported times lie inside `[0,
duration_s]` (`E_TIMES_OUT_OF_MEDIA`) and equal the declared rule evaluated on the row's `info` (`E_RULE_MISMATCH`;
a `custom` rule is the opt-out, noted `N_RULE_CUSTOM`), token centres inside the crop region, canaries re-encoded in
another batch composition agree within `1e-5` rel-L2 (`E_BATCH_INVARIANCE`), pos in `[0, 1] ∪ {-1}`. Eligibility for
`clf` is the default (always eligible for a well-formed set).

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
yavih bench prepare charades 03              # make_manifest.py --check (presence) + bench verify --census
yavih bench verify charades --json           # later checks
```

No derived files, no prepare-time transform. Success of step 03: `make_manifest.py` logs `--check: manifest.csv
identical ... classes.csv identical` and `missing per split 0`; `yavih bench verify charades` reports `status
verified`, `train present 7811/7811`, `test present 1814/1814`, a decode sample with no failure and the media-info
table written; with `--json`, `labels_ok`, `manifest_sha_ok` and `curation_invariants_ok` are true and
`unknown_labels` is 0.

Then `yavih bridge check <bridge.py> --bench charades --out charades.profile.json` must report
`invariance.rerun_bit_identical: true`, `batch_rel_l2` and `order_rel_l2` ≤ `1e-5`, and
`rules checked: video <rule> + spatial`.

## Gotchas

* **Video-level labels on long videos.** A label is any action annotated anywhere in the video (typically 30 s,
  2.3 to 194 s). The template's default, `{"rule": "uniform", "n": 16, "span": "full"}`, covers the whole video; a
  model evaluated on short clips (VideoGLUE's single 2.67 s window at 6 Hz, the template's alternative) sees a tenth
  of a typical video. Either is legal: use what your model was evaluated with and declare it.
* **Black stretches.** Some videos go black part-way (train video `ZSREG` is black from about 6 s to its end at
  14.7 s), so a short window can see nothing but black frames: `yavih features validate` then warns
  `W_CONSTANT_CLIP` for that clip. It is the media, not the bridge: the clip stays in the protocol.
* **Short videos.** The default uniform rule needs no clamp: its times always lie inside the video. 4 videos are
  shorter than the 6 Hz alternative's 2.67 s window (the shortest 2.37 s), where `edge: "clamp"` repeats the last
  frame. Do not loop or pad to the batch maximum.
* **Frame rates differ per video** (740 distinct rates from 6 to 120 fps: 29.97 for 2 483 videos, 30 for 2 261, 25 for 688, 24 for 576, 23.98 for 276; of the other 3 341, 1 175 are within 1 fps of 30, and 1 584 videos in all run at 20 fps or less, 314 of them below 10). A stride counted in frames covers a different span on each
  video; the template states times in seconds (`uniform` rule over `duration_s`). Read `info["fps"]` and `duration_s` per video and report
  the pts you fed.
* **480 is the longer side.** The 480p copy keeps each video's aspect ratio and orientation: 480x270 (4 189 videos), 270x480 (1 898), 480x360 (1 874), 360x480 (749), 320x480 (419) and 15 rarer shapes; 3 135 videos are portrait. Short
  side 256 + centre crop 224 cuts the long side; on portrait videos it cuts the top and bottom. Declare the crop; do
  not adapt it per video.
* **Identical videos.** The release holds 48 groups of byte-identical mp4 files under different ids (47 pairs and
  one triple, 97 files). No group joins train and test. Among the manifest's rows, 39 groups hold two or more train
  videos (34 of them with different labels) and 4 pairs are both test videos, all 4 with different labels: `TJIK7` =
  `MUWG4`, `MYQZJ` = `OOWBP`, `DWIS8` = `F75LG`, `6KGZA` = `T7HZB`. A deterministic bridge gives each pair identical
  features, so its scores tie there: the one place the official script (file order) and yavih's map (one threshold
  per tie group) differ, 1.2e-5 on the authors' example submission. It is the data, not the bridge: the videos stay
  in the protocol as the official split has them.
* **The container length is not the annotated length.** `duration_s` comes from the mp4 and can differ from the
  official `length` column by a fraction of a second; the bridge's times are checked against `duration_s`.
* **An audio track is present but not part of the protocol.** The reading is `v`; do not feed the audio.
* **No dataset or batch statistics.** Normalisation constants come from the model's pretraining recipe only
  (`norm.source`); per-batch normalisation fails `bridge check` batch invariance.
