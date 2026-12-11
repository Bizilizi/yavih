# urbansound8k — setup

## Obtain the data

Source: Zenodo record 1203745, `Zenodo 1203745 v1.0.0` (https://zenodo.org/records/1203745), one open-access
archive, `UrbanSound8K.tar.gz`, linked from the dataset page https://urbansounddataset.weebly.com/urbansound8k.html
(whose download form and the `soundata` loader lead to the same file). No account, form or agreement needed.

Licence: **CC BY-NC 4.0** as the Zenodo record states (the archive's own README says CC BY-NC 3.0); per-clip Freesound
attributions in the archive's `FREESOUNDCREDITS.txt`. Non-commercial use only.

```bash
yavih bench prepare urbansound8k   # lists the prepare steps
yavih bench prepare urbansound8k 01
#   curl https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz -> <media_root>/_archive/ (resumable), then
#   md5    UrbanSound8K.tar.gz == 9aa69802bbf37fb986f71ec1483a196e (as Zenodo lists it)
#   sha256 UrbanSound8K.tar.gz == bac1d1b642484a411d26802dd515102ca9111de689ee8ad4fc5c3b07cb2c2293
#   extracts it into <media_root> (the archive's top directory UrbanSound8K/ stripped), then
#   sha256 metadata/UrbanSound8K.csv == b207f7a53f9e5eb02a5dd71d58fb8b66c88c24c0637b926dc72d9d400a6a2354
PY=python yavih bench prepare urbansound8k 02
#   8 732 wavs in audio/fold1..fold10 (873/888/925/990/936/823/838/806/816/837), every header readable by
#   soundfile, none longer than 4.05 s, audio tree digest
#   e4be565c035d7ffffb02370431797144db8a5ead5ae8b497aded2acbae2c6d10
#   (= sha256 of `cd audio && export LC_ALL=C && sha256sum fold*/*.wav`)
```

* Size: the archive is 6 023 741 708 B (6.0 GB); the 8 732 extracted wavs are 7 088 643 558 B (`budget.media_gb:
  7.09`). Plan about 13 GB while both exist; delete `<media_root>/_archive/` once `02` passes (`ARCHIVE=<path>`
  points step 01 at an archive downloaded elsewhere).
* Zenodo throttles one address after a few requests (HTTP 403 or 429). Step 01 resumes a partial download
  (`curl -C -`): rerun it later, or run it on another host that writes to the same storage.
* Data root: `media_root` defaults to `${data.root}/urbansound8k`. Elsewhere set
  `YAVIH_DATA__URBANSOUND8K__MEDIA_ROOT=/path/to/urbansound8k` or, in `~/.config/yavih/config.toml`:

```toml
[data.urbansound8k]
media_root = "/path/to/datasets/urbansound8k"
```

## Dependencies

None. UrbanSound8K uses no original-author code (`external: []`): the dataset ships no scorer, and the suites that
run it (X-ARES and the ICME 2025 audio encoder challenge, https://github.com/jimbozhang/xares at commit
`4434d00f64f532a431f6719e0b804fe3b436af1c`, PyPI `xares==0.1.3`, `tasks/urbansound8k_task.py` and `xares/task.py`
`run_mlp`) score it as plain accuracy per held-out fold averaged over the ten folds, which is yavih's `clf` scorer
(`acc_mean`); nothing is copied. Prepare-time tools: `curl`, `md5sum`, `sha256sum`, `tar` with gzip, and a python
with `soundfile` for `02`'s header check (`pip install soundfile`, or the yavih `[media]` extra). The bridge decodes
with its own stack (the template uses `soundfile`, whose libsndfile reads every clip, the ADPCM ones included).

## Input contract

One stream, `audio` (`kind: audio`, `layout: dir`, manifest column `rel_path` = `audio/fold<fold>/<clip_id>.wav`
under `media_root`). Per row the reader hands over a `RawStream` over the stored wav, byte for byte (`path`,
`bytes()`, `open()`), in the format of its Freesound original. Nothing is decoded, resampled, down-mixed, trimmed,
padded or normalized, and no statistic is computed.

* Guaranteed `info` keys: `duration_s`, `sample_rate`, `n_samples`, `channels`, `container` (`wav`), `bytes`, from
  the site census (`$YAVIH_HOME/media_info/urbansound8k-<manifest_hash12>.jsonl.gz`) or a live header probe. They
  vary per clip:
  * sample rate: 8 kHz to 192 kHz (44.1 kHz for 5 370 clips, 48 kHz for 2 502, 96 kHz for 610, and eight other rates
    from 8 000 Hz to 192 kHz, among them an odd 11 024 Hz);
  * channels: 7 993 stereo, 739 mono;
  * sample format: 16-bit PCM (5 758), 24-bit PCM (2 753), 32-bit float (169), unsigned 8-bit (43) and ADPCM
    (9: MS ADPCM 8, IMA ADPCM 1);
  * duration: 0.05 s to 4.04 s; 7 333 clips are full 4 s slices (8 ADPCM clips among them run 8 to 37 ms over)
    and 1 399 are shorter (`curation.short_clips`).
* Facts (`meta["facts"]`): none. `protocol.clip_seconds: 4.0` is the longest slice the authors cut, never used to
  cut or pad.
* Materialization: none.
* Folds: each manifest `split` value `"1"…"10"` is read as its own split (806 to 990 rows); features must not depend
  on the fold or the batch.
* Selection rows: `protocol.holdout_groups: [fsid]`. Each fold's probe sets aside whole source recordings of its
  nine training folds (about 10 % of the rows, seeded) and chooses its epoch on them; `probe_fit.json` records the
  group counts. Needs yavih core 1.2.
* The bridge decides and declares in `describe()["input"]["audio"]` (recorded with every number): the temporal rule
  (`full` = the whole clip, `full` with `max_s`/`pad_to_s` = zero padding to a fixed length, `custom` = anything
  else such as repeat padding), the down-mix, the resampler and target rate, the front end (fbank/mel parameters),
  the normalization constants with their source (the model's own pretraining recipe), and the decoder. It reports
  per clip `used = {"audio": {"samples": [[lo, hi]], "pad": [left, right]}}` in native-rate samples.

```yaml
handed_over:
  audio: "the UrbanSound8K wav exactly as stored (RIFF; the sample rate, channel count and sample format of its Freesound original; 4.0 s at most as cut; 8 ADPCM clips decode 8 to 37 ms longer, up to 4.04 s); nothing decoded, resampled, down-mixed, trimmed or padded"
info:
  audio: [duration_s, sample_rate, n_samples, channels, container, bytes]
facts: []
materialize: null
```

## Output contract

`[N, D]` per clip, `N` and `D` fixed for every row of every fold (`shape: fixed`); `dtype` float16 or float32.
Readout `clf` needs no positions (`requires.pos: []`, `requires.streams: []`), so `pos_mode: none` is the choice;
`constant` pos is not legal here because the clips differ in length (a bridge that keeps time tokens writes
`per_sample` pos in media coordinates: `t` = token centre / `duration_s` of the stored clip, `-1` for a token centred
in padding the bridge added; `y = x = -1` for audio). No spatial targets (`target_frame: null`). What validate checks
on every member: the reported audio ranges lie inside `[0, n_samples]` (`E_TIMES_OUT_OF_MEDIA`), they and the padding
equal the declared rule evaluated on the row's `info` within one sample (`E_RULE_MISMATCH`; a `custom` rule is a
legitimate opt-out, noted as `N_RULE_CUSTOM`, and keeps the in-media check), canaries re-encoded in another batch
composition agree within `1e-5` rel-L2 (`E_BATCH_INVARIANCE`), pos in `[0, 1] ∪ {-1}`. Eligibility for `clf` is the
default (`N_ELIGIBILITY` always eligible for a well-formed set).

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
yavih bench verify urbansound8k --census --json     # writes the media-info table once per site
yavih bench verify urbansound8k --json
```

No derived files, no prepare-time transform. Success: `status verified`, every fold `present` with all its rows
(`1 present 873/873` … `10 present 837/837`), `decode sample ok=30 failed=0`, `media_info present rows=8732`; with
`--json`, `labels_ok`, `manifest_sha_ok` and `curation_invariants_ok` are true and `unknown_labels` is 0.
`yavih bench prepare urbansound8k 03 -- --check` re-derives the manifest from the staged metadata and must report
both files identical.

Then `yavih bridge check <bridge.py> --bench urbansound8k --out urbansound8k.profile.json` must report
`invariance.rerun_bit_identical: true`, `batch_rel_l2` and `order_rel_l2` ≤ `1e-5`, and
`rules_checked: {audio: {temporal: "full"}}` (or your declared rule).

## Gotchas

* **Every clip has its own format.** The authors kept each Freesound original's sample rate (8 kHz to 192 kHz),
  channel count and sample format. Read `info["sample_rate"]` and `info["channels"]` per clip, resample each clip
  from its own rate to the model's, and declare the down-mix; a bridge that assumes 44.1 kHz stereo passes `bridge
  check` on most clips and feeds the others at the wrong speed. Decode with a reader that handles ADPCM, unsigned
  8-bit and float WAV (libsndfile through `soundfile` does).
* **Variable length.** 1 399 clips are shorter than 4 s, some only 50 ms. A fixed `N` needs either a fixed input
  length (zero padding to 4 s, `{"rule": "full", "max_s": 4.0, "pad_to_s": 4.0}`, or to the model's own length) or
  pooling over a variable token count; never pad to the batch maximum. Zero padding a 0.3 s dog bark to 10 s makes
  the input 97 % silence and skews per-clip normalization: choose the fill deliberately and declare it (repeat
  padding is a `custom` rule).
* **No dataset or batch statistics.** Per-batch or per-corpus normalization (or BatchNorm in train mode) fails `bridge
  check` batch invariance; normalization constants come from the model's pretraining recipe only (`norm.source`).
* **Vocabulary.** The logit index is `classes.csv` (sorted names), which here equals the upstream `classID` digit in
  the file name (`air_conditioner` = 0 … `street_music` = 9) and the X-ARES class map; the bridge never sees labels.
* **Folds are the official ones.** The dataset page asks for 10-fold cross-validation on the predefined folds, never
  a reshuffle, a 5-fold split or one train/test split: slices of one recording sit in one fold, and the folds differ
  in difficulty. Five Freesound recordings (152 clips) appear in two folds, each fold under a
  different class (`106905` siren / engine_idling, `132016` street_music / jackhammer, `176638` car_horn /
  engine_idling, `180937` jackhammer / drilling, `77751` drilling / jackhammer); kept as released, since re-splitting
  would break comparability with every published UrbanSound8K number.
