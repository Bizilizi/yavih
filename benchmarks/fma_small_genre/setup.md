# fma_small_genre — setup

## Obtain the data

Source: the official FMA object store, linked from the README of github.com/mdeff/fma at commit
`607364e7d8263f890d23c838802f29637600611f`: `https://os.unil.cloud.switch.ch/fma/fma_small.zip` (the audio) and
`https://os.unil.cloud.switch.ch/fma/fma_metadata.zip` (the splits and genres). Plain HTTPS, no account or agreement.

Licence: the metadata is CC BY 4.0; the audio is distributed under the licence each artist chose (per track in
`tracks.csv`, `('track', 'license')`), mostly Creative Commons BY, BY-NC, BY-NC-SA and BY-NC-ND. Research use; keep
the artists' attributions.

```bash
yavih bench prepare fma_small_genre       # lists the prepare steps
ROOT=/path/to/datasets/fma yavih bench prepare fma_small_genre 01
#   downloads both zips into $ROOT/downloads/ (resumable) and checks
#     sha256 fma_small.zip    == f923bbef327820456d50965c3c320c3c7b6dab8456449429fd78f7ec96a5d02c   (7 679 594 875 B)
#     sha256 fma_metadata.zip == d9527a5297a65da31c5676484d5047c3e2b8a8060ce72a46e26158be736bf265   (358 412 441 B)
#   extracts both with Python's zipfile into $ROOT, then checks
#     sha256 fma_metadata/tracks.csv == f73260fd112b8cd42bcd4f7c8918fc66b19d9d4c7b97f4faedce524b59e95d6b
#     sha256 fma_small/checksums     == d383729de53444db45da2de2807c22fb78a06e4ed329065b619dcae92a342106
ROOT=/path/to/datasets/fma yavih bench prepare fma_small_genre 02
#   8 000 mp3 under fma_small/, `sha1sum -c fma_small/checksums` (reads 7.98 GB once)
```

* Size: 8.04 GB to download; extracted, `fma_small/` is 7.98 GB (8 000 mp3) and `fma_metadata/` 1.46 GB. Staging
  needs about 17.5 GB (8.04 + 7.98 + 1.46) until the zips are deleted. The frozen manifest reads 7 997 of the mp3
  (all but the three without audio), 7.98 GB. The zips can be deleted after step 02.
* Time: step 01 took about 16 minutes on a network file system (2 downloading at 70 MB/s, 12 extracting), step 02
  under a minute.
* Do not extract with `unzip`: some builds reject the archives' compression (mdeff/fma issue 5); step 01 uses Python's
  `zipfile` (`7z x` works too).
* Data root: `media_root` defaults to `${data.root}/fma`. Elsewhere set
  `YAVIH_DATA__FMA_SMALL_GENRE__MEDIA_ROOT=/path/to/fma` or, in `~/.config/yavih/config.toml`:

```toml
[data.fma_small_genre]
media_root = "/path/to/datasets/fma"
```

## Dependencies

None. The folder imports no original-author code (`external: []`): the score is top-1 accuracy, which the FMA
baselines (`baselines.ipynb` of mdeff/fma @ 607364e, sklearn `score`) and X-ARES (`xares` 0.1.3,
`src/xares/metrics.py`) both compute and yavih's `acc` is. Prepare-time tools: `curl`, `sha256sum`, `sha1sum` and a
python (step 01 extracts with its `zipfile`). The bridge template decodes the mp3 with PyAV (`pip install av`, in the
yavih `[media]` extra); the census of `yavih bench verify fma_small_genre --census` reads the mp3 headers with
soundfile (libsndfile 1.1 or newer, which reads MP3; also in `[media]`), with PyAV as its fallback.

## Input contract

One stream, `audio` (`kind: audio`, `layout: dir`, manifest column `rel_path` = `fma_small/<id[:3]>/<id>.mp3` under
`media_root`). Per row the reader hands over a `RawStream` over the stored mp3, byte for byte (`path`, `bytes()`,
`open()`). Nothing is decoded, resampled, downmixed, trimmed, padded or normalized, and no statistic is computed.

* Guaranteed `info` keys: `duration_s`, `sample_rate`, `n_samples`, `channels`, `container` (`mp3`), `bytes`, from the
  site census (`$YAVIH_HOME/media_info/fma_small_genre-<manifest_hash12>.jsonl.gz`) or a live header probe. Over the
  7 997 read tracks: 44 100 Hz stereo 7 490, 48 000 Hz stereo 411, 44 100 Hz mono 82, 22 050 Hz stereo 11,
  22 050 Hz mono 3; durations 29.96–30.00 s except three training tracks (`098565` 1.63 s, `098567` 0.54 s,
  `098569` 1.56 s). Every other track decodes (libsndfile or PyAV) to exactly `n_samples` samples.
* Facts (`meta["facts"]`): none. `protocol.clip_seconds: 30.0` is the nominal excerpt length, never used to cut or pad.
* Materialization: none.
* The bridge decides and declares in `describe()["input"]["audio"]` (recorded with every number): the temporal rule
  (the template's default: `segments` of three 10 s windows over [0, 30 s), X-ARES's crop length; `full` = the whole
  excerpt; `span` = one window; `custom` = anything else), the downmix, the resampler and target rate, the front end,
  the normalization constants with their source, and the decoder. It reports per clip
  `used = {"audio": {"samples": [[lo, hi], …], "pad": [left, right]}}` in native-rate samples.

```yaml
handed_over:
  audio: "the FMA mp3 exactly as stored (MPEG Layer III, 30 s excerpts, mostly 44.1 kHz stereo; three training clips are 0.5–1.6 s); nothing decoded, resampled, cut or padded"
info:
  audio: [duration_s, sample_rate, n_samples, channels, container, bytes]
facts: []
materialize: null
```

## Output contract

`[N, D]` per clip, `N` and `D` fixed for every row of the three splits (`shape: fixed`); `dtype` float16 or float32.
Readout `clf` needs no positions (`requires.pos: []`, `requires.streams: []`), so `pos_mode: none` is fine; a bridge
that keeps time tokens writes `per_sample` pos in media coordinates (`t` = token centre / `duration_s` of the stored
clip, `-1` for a token centred in padding the bridge added; `y = x = -1`): durations differ by a few milliseconds
between tracks and by much more for the three short ones, so `constant` pos is wrong. No spatial targets
(`target_frame: null`). What validate checks on every member: the reported audio ranges lie inside `[0, n_samples]`
(`E_TIMES_OUT_OF_MEDIA`), they and the padding equal the declared rule evaluated on the row's `info` within one sample
(`E_RULE_MISMATCH`; a `custom` rule is noted as `N_RULE_CUSTOM` and keeps the in-media check), canaries re-encoded in
another batch composition agree within `1e-5` rel-L2 (`E_BATCH_INVARIANCE`), pos in `[0, 1] ∪ {-1}`. Eligibility for
`clf` is the default.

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
ROOT=/path/to/datasets/fma yavih bench prepare fma_small_genre 03   # make_manifest.py --check, then bench verify --census
yavih bench verify fma_small_genre --json
```

No derived files, no prepare-time transform. Success: `make_manifest.py --check` reports `manifest.csv identical` and
`classes.csv identical` with `media: missing 0; {'checksummed': 7997, 'identical_mp3_groups': 0,
'cross_split_identical_mp3': 0}`; `bench verify` reports `status verified`, `training present 6397/6397`,
`validation present 800/800`, `test present 800/800`, `read` and `decode_sample` `ok=30 failed=0`, `media_info
present rows=7997`, `labels_ok`, `manifest_sha_ok` and `curation_invariants_ok` true and `unknown_labels` 0. The
census takes under a minute (about 400 headers per second); the media fingerprint of the official archive is
`3d25557e1fa3…`.

Then `yavih bridge check <bridge.py> --bench fma_small_genre --out fma_small_genre.profile.json` must report
`invariance.rerun_bit_identical: true`, `batch_rel_l2` and `order_rel_l2` ≤ `1e-5`, and
`rules_checked: {audio: {temporal: "segments"}}` (or your declared rule).

## Gotchas

* **Three training mp3s are corrupt after their first second.** `098565`, `098567` and `098569` (Hip-Hop, one
  artist) carry a header for 0.5–1.6 s and an MPEG stream that breaks inside it: libsndfile and a strict PyAV decode
  (`yavih.media.decode.audio`) raise, the ffmpeg CLI decodes what it can with an error. The template skips the packets
  PyAV rejects and zero-fills the rest; a bridge that raises `yavih.MediaUndecodable` for them loses three of 6 397
  training rows (reported missing, not a failure). Never let a decoder exception abort the shard. The first of them
  is a smoke row, so `yavih plan smoke` meets this case.
* **Three more mp3s of the archive hold no audio** (`099134`, `108925`, `133297`: tag bytes only); they are excluded
  from the manifest, so training has 799 Electronic, Experimental and Rock tracks and 800 of every other genre.
* **Mixed sample rates.** 411 read tracks are 48 kHz and 14 are 22.05 kHz: resample each track from its own
  `info["sample_rate"]`; a bridge that assumes 44.1 kHz passes every check and plays those tracks at the wrong pitch.
  The same holds for channels: 85 tracks are mono.
* **Use the decoded length, never a hard-coded 30 s.** 58 % of the excerpts end before 30 s (4 219 tracks at 29.977 s,
  44.1 kHz: the third 10 s window is short by 1 033 samples; 529 at 48 kHz) and the `segments` rule pads them; the
  other 3 350 are 30.003 s, 119 samples longer than the span, and get no padding; `used` must match the rule on
  each row's `info` within one sample.
* **No dataset or batch statistics.** Normalization constants come from the model's pretraining recipe only
  (`norm.source`); per-batch statistics fail `bridge check` batch invariance.
* **Vocabulary.** The logit index is `classes.csv`, the eight top-level genres in X-ARES's order (Hip-Hop, Pop, Folk,
  Experimental, Rock, International, Electronic, Instrumental), not the alphabetical order of `genre_top` and not
  FMA's numeric genre ids; the bridge never sees labels.
* **The split is the official one, all three parts.** Training (6 397) trains the probe, validation (800) is
  where it chooses its epoch (`splits.validation`; extracted like training, never scored; needs yavih core 1.2) and
  test (800) is scored. Extract all three. X-ARES trains on the official training tracks,
  and both its valid and its test tar (Zenodo record 14725056) hold the 800 official validation tracks; no track of
  this test split is in any X-ARES tar.
