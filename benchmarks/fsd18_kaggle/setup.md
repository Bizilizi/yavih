# fsd18_kaggle — setup

Read this before writing a bridge. `yavih bench info fsd18_kaggle --setup` prints it; the benchmark itself is
described in [`README.md`](README.md).

## Obtain the data

Source: Zenodo record 2552860, FSDKaggle2018 version 1.0, DOI `10.5281/zenodo.2552860`,
<https://zenodo.org/records/2552860>; plain HTTP, no account or agreement. Four files, 4 580 957 537 bytes
(4.58 GB):

| file | bytes | Zenodo md5 |
|---|---|---|
| `FSDKaggle2018.audio_train.zip` | 4 057 528 787 | `a8b47ff4b52022c178f88fa5c6f080d0` |
| `FSDKaggle2018.audio_test.zip` | 523 294 304 | `f85c8665c3fc39311ea1b748e194a81d` |
| `FSDKaggle2018.meta.zip` | 128 508 | `f16828ac8be0e5285b9175a12f90d784` |
| `FSDKaggle2018.doc.zip` | 5 938 | `4f2d1ac88f33a62f9db3108b269ee1b7` |

Step 1 checks both the md5 and the sha256 of every file (the sha256s are in `benchmark.yaml` `source.sha256`).
Zenodo refuses an address that sends many requests in a short time (HTTP 403 or 429): wait and run step 1
again; it resumes.

Licence: the dataset as a whole CC BY 4.0 (`FSDKaggle2018.doc/LICENSE-DATASET`); each clip carries its
uploader's licence (CC0, CC BY, or CC BY-NC for 3 train clips), listed in the `license` column of the two
metadata CSVs and of the manifest; attribution of CC BY clips is required if you redistribute audio.

Disk: 4.58 GB of archives, 6.41 GB extracted (11 073 wav files). The archives can be deleted after step 2.

```bash
yavih bench prepare fsd18_kaggle      # lists the prepare steps (FOLDER and YAVIH_BENCH are set for each)
# 1. the four Zenodo files, md5 and sha256 checked (resumable; a few minutes on a fast link)
DL=/path/to/fsd18_kaggle_download yavih bench prepare fsd18_kaggle 01
# 2. unzip into the media root, check the metadata sha256s, the counts and every WAV header
DL=/path/to/fsd18_kaggle_download ROOT=/path/to/datasets/fsd18_kaggle yavih bench prepare fsd18_kaggle 02
```

Result layout (= `data.roots.media_root`, default `${data.root}/fsd18_kaggle`):
`FSDKaggle2018.audio_train/<fname>.wav` (9 473), `FSDKaggle2018.audio_test/<fname>.wav` (1 600),
`FSDKaggle2018.meta/{train_post_competition,test_post_competition_scoring_clips}.csv`, `FSDKaggle2018.doc/`.
To point yavih at another location: `export YAVIH_DATA__FSD18_KAGGLE__MEDIA_ROOT=/path/to/fsd18_kaggle` or
`[data.fsd18_kaggle] media_root = "/path/to/fsd18_kaggle"` in the site config.

## Dependencies

None (`external: []`). To obtain the data: `wget`, `md5sum` / `sha256sum`, `unzip`, and, for steps 2 and 3, a
python with `soundfile` (`yavih[media]` has it): step 2 reads every WAV header with it, and step 3 runs
`make_manifest.py`, which also imports `yavih`. Both steps call `python` from `PATH`; when that is not the
environment yavih is installed in, name it: `PY=/path/to/python yavih bench prepare fsd18_kaggle 02` (the same for
`03`). Decoding the wav is the bridge's job, in the model env, with the model's own stack.

Where the scoring code comes from, part by part:

- scorer, `acc` (the second metric): the core `clf` metric (exact-argmax accuracy), the metric X-ARES scores
  FSD18-Kaggle with (https://github.com/jimbozhang/xares @ `4434d00f64f532a431f6719e0b804fe3b436af1c`,
  `src/tasks/fsdkaggle2018_task.py`: `TaskConfig` default `metric="accuracy"`; PyPI `xares==0.1.3`); nothing is
  copied or imported, the core computes the same number;
- scorer, `map_at_3` (headline): rung 2, the official DCASE 2018 Task 2 baseline,
  https://github.com/DCASE-REPO/dcase2018_baseline @ `5c5a0f6aff27280c0b86d73d90a84bacf51adb24`,
  `task2/evaluation.py` (`TOP_N`, `get_top_predicted_classes`, `avg_precision`, the overall MAP of `print_maps`)
  copied into this folder's `eval.py`, with the changes its header comment lists;
- readout: yavih's core `clf` probe; X-ARES's own readout (LayerNorm + Linear) is not copied
  (`metrics.notes`).

## Input contract

One stream, `audio` (kind `audio`, `layout: dir`, file = `<media_root>/<rel_path>`). Per row the reader hands over
a `RawStream` whose `bytes()` / `open()` are the stored wav byte for byte: RIFF WAV, PCM16, 44 100 Hz, mono,
0.300–30.000 s (13 230 to 1 323 000 frames; median 4.0 s). 1 582 clips are shorter than 1 s (1 340 train, 242
test). Nothing is decoded, resampled, cut, padded or normalized.

Guaranteed `info` keys (from the site census written by `yavih bench verify fsd18_kaggle --census`, else a live
header probe): `duration_s` (= `n_samples / sample_rate`), `sample_rate` (44100), `n_samples`, `channels` (1),
`container` (`wav`), `bytes`. `meta == {"facts": {}}`. No materialization.

The bridge decides, and declares in `describe()["input"]["audio"]`: how much of the clip it reads (`temporal`:
`span` with `start_s` / `length_s` / `pad`, `full` with `max_s` / `pad_to_s`, or `segments`), how short clips are
padded, the resampler and target rate, the front end (fbank, mel count, window and hop, `dither: 0`), the
normalization constants with their source, and the decoder. It reports per clip in `used["audio"]` the native-rate
sample ranges it read and the padding it added (`{"samples": [[lo, hi]], "pad": [left, right]}`), which validate
re-evaluates on the row's `info`. X-ARES, the reference, hands its encoders the whole clip resampled to the
encoder's rate with `soxr` (`src/xares/audiowebdataset.py`). That is the reference's choice for its own encoders,
not part of the protocol, and it is not what `bridge_template.py` does as shipped: the template reads the first
10 s of the clip (`span`, zero-padded), which cuts 200 of the 1 600 test clips and 2 185 of the 9 473 train clips.
To read the whole clip as X-ARES does, declare `full` or `segments` and pool to one fixed `(N, D)`.

```yaml
handed_over:
  audio: "the FSDKaggle2018 wav exactly as stored (RIFF WAV, PCM16, 44.1 kHz, mono; 0.300–30.000 s over the frozen rows); nothing decoded, resampled, cut or padded"
info:
  audio: [duration_s, sample_rate, n_samples, channels, container, bytes]
facts: []
materialize: null
```

## Output contract

`feats [N, D]` per row with ONE `(N, D)` for every row of both splits (`shape: fixed`): with durations from 0.3 to
30 s, a bridge whose token count follows the clip length must fix it by its declared rule (`span` with
`pad: zeros`, `full` with `pad_to_s`) or by pooling, never by padding to the longest clip of the batch. `clf`
ignores positions, so every well-formed feature set is eligible and `pos_mode: none` is the default. If a bridge
writes positions anyway they are media coordinates: `t` = token centre in seconds / `info.duration_s` (so
`per_sample`, durations differ), `-1` for a token centred in added padding, `y = x = -1`. The probe scores the
1 600 test rows with `acc` and `map_at_3`, from the head's 41 class scores. Validate checks, on every member:
`E_TIMES_OUT_OF_MEDIA`, `E_RULE_MISMATCH` (`used` differs from the declared rule evaluated on the row's `info` by
more than one sample), `E_BATCH_INVARIANCE`, `E_POS_RANGE`, `E_DEAD_ROWS`, fixed `N` / `D`; `bridge check` adds
rerun bit-identity and the alone / shuffled invariance passes.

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

No derived files, nothing to materialize. Step 3 re-derives the manifest from the staged metadata and WAV headers,
checks it against the committed files and writes the media-info census:

```bash
yavih bench prepare fsd18_kaggle 03          # make_manifest.py --check + bench verify --census
yavih bench verify fsd18_kaggle --census     # or just the census and the checks
```

Success: `make_manifest.py --check` reports both files identical, then `bench verify` reports the manifest and
labels ok, `train present 9473/9473`, `test present 1600/1600`, a read sample and a decode sample with no
failure, and the media-info table written for 11 073 rows.

## Gotchas

1. **Resampling is yours.** The file is **44 100 Hz**. Resample with a proper filter (torchaudio, soxr), never
   decimate by slicing; declare the target rate and the resampler in `front_end`.
2. **Short clips are padded by you, and the padding is in the signal.** Half the clips are under 4 s and 1 582
   under 1 s: in a 10 s window they are mostly zeros. Per-clip mean / std normalisation over such a window rescales
   silence into signal: use the model's pretraining constants, unless per-clip statistics are its own recipe;
   then declare them. Batch statistics fail `E_BATCH_INVARIANCE`.
3. **Long clips are cut by you.** Clips run to 30 s; a head window of 10 s drops the rest of a long clip.
   Reading more (`full` with `max_s`, or `segments`) is legal; whatever you read is declared and reported in
   `used`.
4. **`used` is in native samples.** Ranges are half-open `[lo, hi)` at 44 100 Hz of the stored file and `pad`
   counts the native-rate samples the rule adds, even if you pad after resampling.
5. **Fixed N.** A variable-length front end (`full` without `pad_to_s`) gives a different token count per clip;
   padding to the batch maximum makes `N` depend on the batch and fails `bridge check`.
6. **No video.** `streams == ("audio",)`; a video-only model raises `yavih.NotApplicable` in `__init__`.
7. **Noisy train labels are part of the protocol.** 5 763 of the 9 473 train clips carry labels nobody verified
   (`manually_verified` 0). The probe trains on all of them; do not filter train rows in the bridge or elsewhere.
