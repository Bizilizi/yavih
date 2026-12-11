# ravdess_emotion — setup

## Obtain the data

Public, no account: the owners' release of RAVDESS on Zenodo, record 1188976, pinned as `zenodo-1188976-v1.0.0`
(licence CC BY-NC-SA 4.0). Three numbered steps stage it under `$(yavih config get ravdess_emotion.media_root)`
(`${data.root}/ravdess_emotion` unless configured):

```bash
yavih bench prepare ravdess_emotion          # lists the steps (FOLDER and YAVIH_BENCH are set for each)
yavih bench prepare ravdess_emotion 01       # 24 zips -> <root>/zips/ (13 357 344 723 B), size + md5 + sha256 checked
yavih bench prepare ravdess_emotion 02       # extract 1 440 mp4, write members.txt, check the tree digest
yavih bench prepare ravdess_emotion 02 -- --remove-zips   # the same, then delete <root>/zips/ (13.4 GB)
yavih bench prepare ravdess_emotion 03       # make_manifest.py --check + yavih bench verify --census
```

- Step 01 fetches `Video_Speech_Actor_01.zip` … `Video_Speech_Actor_24.zip` (500-600 MB each) from
  `https://zenodo.org/records/1188976/files/<name>?download=1`. Each file's size and md5 are Zenodo's, its sha256 is
  pinned in the step (and in `benchmark.yaml` `manifest.upstream.upstream_files`). The step resumes: a file already
  there with the right size is only checked. Zenodo answers HTTP 403 or 429 to an address that sends many requests in
  a short time: the step then stops with curl's error. Wait (an hour is usually enough) and rerun step 01, which
  resumes; do not fetch the files from another source.
- Step 02 keeps the 1 440 audio-video speech files (`video/Actor_<AA>/01-01-*.mp4`), the one stored file of both
  streams; the video-only `02-01-*` files in the same zips are not extracted. The sha256 of the `sha256sum` listing of
  the 1 440 files is `benchmark.yaml` `source.sha256["media.sha256sum"]`.
- Disk: 13.4 GB for the zips while extracting; the staged tree keeps 6.8 GB of mp4.
- The record's audio-only speech files (`Audio_Speech_Actors_01-24.zip`) and song recordings (`Video_Song_*`,
  `Audio_Song_*`) are not read by this benchmark: do not fetch them.
- A tree that is already staged (`<media_root>/video/Actor_<AA>/01-01-*.mp4`, a shared read-only copy included):
  set `media_root` to it, skip steps 01 and 02 and run step 03 alone. Step 03 only reads the data root; what it
  writes (the census, the data status) goes under `$YAVIH_HOME`.

## Dependencies

None: `external` is empty. Prepare-time tools: `bash`, `curl`, `md5sum`, `sha256sum` (coreutils) and Python; step
03's `yavih bench verify --census` reads the mp4 headers with the yavih `media` extra (PyAV). The folds are drawn by scikit-learn's
`KFold(5, shuffle=True, random_state=42)` as mteb calls it; `make_manifest.py` carries a copy of its index arithmetic
(scikit-learn is not needed, and is compared with when installed). The `--mteb hf` cross-check of `make_manifest.py`
needs `pyarrow` and `fsspec`; nothing else does.

Grounding, per part: the scorer is the suite's implementation of the task, MVEB's `RAVDESSAVClassification` (mteb,
https://github.com/embeddings-benchmark/mteb at commit `9ce1378a8cc2c92d68a8caf54f138f79de02cba7`,
`mteb/tasks/classification/eng/ravdess_av_classification.py` and `mteb/abstasks/classification.py`): accuracy per
held-out fold, mean over the five folds, which is the core `acc_mean`; its fold draw (scikit-learn 1.9.0
`sklearn/model_selection/_split.py` `KFold._iter_test_indices`) is copied into `make_manifest.py`
(`kfold_test_indices`). The readout is yavih's `clf` probe, not mteb's 8-shot logistic regression
(`benchmark.yaml` `metrics.notes`). No procedure.

## Input contract

One file, two streams: each row's audio-video mp4 is handed over as stored, as `video` (its H.264 track, 1280x720 at
29.97 fps) and as `audio` (its own AAC track, 48 kHz stereo, 2.94 to 5.27 s), which is the track MVEB reads. Each
stream's `info` holds the facts of its track. There are no label facts (`facts: []`) and nothing is materialized.
Which frames, which crop, which audio window, the down-mix, the resampler (48 kHz to the model's rate), the front end
and the normalization are the bridge's to choose and declare in `describe()["input"]`. The reading (`a`, `v`, `av`)
decides which streams the bridge reads.

```yaml
handed_over:
  video: "the owners' audio-video mp4 exactly as stored (H.264 1280x720 at 29.97 fps; its own AAC track is the audio stream); nothing decoded, cut, resized or cropped; a v reading must not read this file for sound"
  audio: "the same mp4 as video, read for its AAC track (48 kHz, stereo, 2.94 to 5.27 s by the header); nothing decoded, resampled, trimmed or padded"
info:
  video: [duration_s, fps, n_frames, width, height, container, bytes]
  audio: [duration_s, sample_rate, n_samples, channels, container, bytes]
facts: []
materialize: null
```

## Output contract

A fixed `[N, D]` feature matrix per row (the same `N` and `D` for every row of a run), scored by the `clf` probe in
five folds: for each fold, a probe trained on the four other folds predicts the held-out fold. No positions are
required (`pos` optional; when given, in media coordinates), no stream tags, no grid, no time bins. `validate` checks
shape, finiteness, coverage of every fold and the declared temporal rules against each row's `info`.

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

After step 03, `make_manifest.py` prints `--check: manifest.csv identical ... classes.csv identical`, and
`yavih bench verify ravdess_emotion --census` reports status `verified`, 288/288 rows present in each of `fold0` …
`fold4`, `labels_ok`, a successful read sample and the media-info table written. To verify by hand at any time:

```bash
yavih bench verify ravdess_emotion --census
```

## Gotchas

- The audio is the mp4's own AAC track, 48 kHz stereo, as MVEB reads it (MVEB stores it down-mixed to 16 kHz mono).
  Down-mix and resample to the model's rate in the bridge and declare both. The decoded track is longer than the
  header's `n_samples`: its length is `n_samples` rounded up to a whole AAC frame of 1 024 samples (5 to 1 003
  samples more on these files), and the surplus is at the end. Cut the tail to the declared ranges, never the head,
  and declare the fit.
- A `v` reading must not decode the audio track: `video` and `audio` are the same file.
- Clips are 3 to 5 s. A model input padded to 10 s is mostly silence or repeated frames: declare the fill in the
  temporal rule; normalize with the model's own constants, never with per-batch statistics.
- A centre crop of the 1280x720 frame keeps the middle 720x720, which holds the actor's face and shoulders; a crop
  that keeps less of the frame can cut the face off for an actor who leans.
- The five folds are not grouped by actor. A bridge that reads `clip_id`, `row` or the fold (the file name holds
  the emotion code, `01-01-EE-…`) leaks the label: features must depend on the media only.
