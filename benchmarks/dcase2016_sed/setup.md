# dcase2016_sed — setup

The agent's first read for DCASE 2016 task 2 in HEAR 2021's protocol. `benchmark.yaml` is the machine truth;
`README.md` says what the benchmark is.

## Obtain the data

`obtain.tier: auto`: public, ungated, no account. The organisers of DCASE 2016 task 2 (Lafay, Benetos, Lagrange)
published the data as two archive.org items, the download links of the challenge page
(https://dcase.community/challenge2016/task-sound-event-detection-in-synthetic-audio); hear-preprocess pins the same
URLs and md5s. The protocol is HEAR 2021's `dcase2016_task2` task: hear-preprocess and hear-eval-kit at the
revision `hear-preprocess@610d864b2c0f7064eaeced98ee8992d3914d58f1; hear-eval-kit@855964977238e89dfc76394aa11c37010edb6f20`
(`source.revision`); the folder carries the parts it uses, nothing is installed from them.

- **Step 01** downloads, into `<media_root>/downloads/`, and checks (sha256 and HEAR's md5):
  - `https://archive.org/download/dcase2016_task2_train_dev/dcase2016_task2_train_dev.zip`, 125 450 464 B, sha256
    `789563e5631974cfa4d219cc7978f0059587e13b7fb84d4eb95ae1a8da7fece1` (the 18 development mixtures, and 220
    isolated training samples the protocol does not read);
  - `https://archive.org/download/dcase2016_task2_test_public/dcase2016_task2_test_public.zip`, 328 618 451 B,
    sha256 `615d930026cf89de695057f9a9e48d77c07325059daf742c3dcc2ab780d0af8f` (the 54 public-test mixtures).
- **Step 02** extracts the 72 mixtures to `<media_root>/sound/<stem>.wav` (0.76 GB) and their annotations to
  `<media_root>/annotation/<stem>.txt`, each member checked against its CRC-32; `KEEP_ZIPS=0` deletes the zips
  afterwards.
- **Step 03** re-derives the manifest from the staged annotations (`make_manifest.py --check`, which also checks
  every wav header) and runs the census.
- Licence: development archive CC BY 3.0, public test archive CC BY 4.0; cite the IEEE DCASE 2016 Challenge.
- HEAR's own task archive (Zenodo record 6332517, 518 MB) is not needed; `make_manifest.py --hear-archive` compares
  the frozen split and events with it (its docstring says how).

```bash
yavih bench prepare dcase2016_sed      # lists the prepare steps (FOLDER and YAVIH_BENCH are set for each)
yavih bench prepare dcase2016_sed 01   # the two zips (ROOT= overrides media_root)
yavih bench prepare dcase2016_sed 02   # sound/*.wav and annotation/*.txt (KEEP_ZIPS=0 deletes the zips)
yavih bench prepare dcase2016_sed 03   # make_manifest.py --check, then yavih bench verify --census
```

## Dependencies

None to install: `external: []`. sed_eval is on PyPI as an sdist only (no wheel) and drags in dcase_util; HEAR's
hear-eval-kit pins numpy 1.19, tensorflow and an old PyTorch Lightning. The folder carries their code instead:

- Scorer: rung 2. `hear_score.py` copies `heareval/score.py` of hear-eval-kit @
  `855964977238e89dfc76394aa11c37010edb6f20` (the `event_onset_200ms_fms` and `segment_1s_er` scores);
  `sed_eval_metrics.py` copies the event-based and segment-based metrics of sed_eval @
  `0cb1b6d11ceec4fe500cc9b31079c9d8666ed6eb` (MIT, notice kept) with dcase_util's container reduced to lists.
- Procedure and readout: rung 2. `hear_split.py` copies the split and the annotation reading of hear-preprocess @
  `610d864b2c0f7064eaeced98ee8992d3914d58f1`; `hear_predictions.py` copies the frame labels, the MLP, the grid and
  the event decoder of hear-eval-kit; `sed.py` re-expresses its training loop without PyTorch Lightning.
- The probe needs torch (the `probe` extra); the census and `make_manifest.py` read wav headers with the standard
  library; step 01 needs `curl`, `sha256sum` and `md5sum`.

## Input contract

One stream per row, `audio`: `sound/<stem>.wav` under `media_root` (`layout: dir`), the organisers' file as stored.

- `audio` — 120.0 s of 44.1 kHz mono 16-bit PCM in every row: `info` `duration_s` 120.0, `sample_rate` 44 100,
  `n_samples` 5 292 000, `channels` 1, `container` `wav`, `bytes` 10 584 044.
- `meta["facts"] == {}`. Nothing else reaches the bridge (no label, event, split or simulation parameter).
- Materialization: none. Nothing is decoded, cut, resampled or padded.

The bridge decides, and declares in `describe()["input"]`: the resampling to the model's rate, the front end, the
window the encoder sees and the hop between token times, and how the file's edges are padded. HEAR's API asks a
model for timestamp embeddings at a hop of at most 50 ms over the whole file; the template emits one token per
50 ms (2 400 tokens).

```yaml
handed_over:
  audio: "the mixture's WAV file (sound/<stem>.wav from the organisers' archive) exactly as stored: 120 s, 44.1 kHz, mono, 16-bit PCM; nothing decoded, resampled, cut or padded"
info:
  audio: [duration_s, sample_rate, n_samples, channels, container, bytes]
facts: []
materialize: null
```

## Output contract

`encode` returns `(feats, pos, used)`: `feats` `[B, N, D]` with one fixed `(N, D)` for every row; `pos` `[B, N, 4]`
= `(stream, t, y, x)` in media coordinates — `t` = token centre seconds / `info.duration_s`, `y = x = -1`; `used`
reports the sample ranges and padding fed.

What the scorer does with them: every audio token with a `t` becomes one frame at `t · duration_s` in milliseconds
(rounded to 0.01 ms); tokens at the same time are averaged into one frame (HEAR's frame-wise classifier reads one
embedding per timestamp). HEAR's MLP is trained on the frames of the 44 `train` files, selected on the 14 `valid`
files and scored on the 14 `test` files; the hop between frames sets the decoder's median-filter width
(`round(250 ms / hop)` frames). Eligibility (`yavih features validate`): tokens need `t` (`pos: [t]`) and an audio
stream, and on the median sampled clip all **120 of the 120 seconds** must hold a timed token (`t_bins: 120`);
otherwise the probe writes `not_applicable`. Targets live in time only (`target_frame: null`).

```yaml
shape: fixed
coordinates: media
target_frame: null
requires:
  pos: [t]
  streams: [audio]
  grid: null
  t_bins: 120
```

## Prepare & verify

```bash
# point yavih at the data: either
export YAVIH_DATA__DCASE2016_SED__MEDIA_ROOT=/path/to/datasets/dcase2016_sed
#   or [data] root = "/path/to/datasets" in ~/.config/yavih/config.toml (then ${data.root}/dcase2016_sed is used)
yavih bench prepare dcase2016_sed 01
yavih bench prepare dcase2016_sed 02
yavih bench prepare dcase2016_sed 03   # runs the next two lines
python "$(yavih bench path dcase2016_sed)/make_manifest.py" --check   # the staged annotations re-derive the frozen manifest
yavih bench verify dcase2016_sed --census                             # presence, a read and decode sample, the media-info table
```

There are no derived files and no materialization. Success looks like:

```
dcase2016_sed: manifest sha ok; labels ok; curation ok; targets_sha_ok=None; derived_sha_ok=None; status verified
  train    present 44/44  missing_first10=[]
  valid    present 14/14  missing_first10=[]
  test     present 14/14  missing_first10=[]
  read sample ok=30 failed=0
  decode sample ok=30 failed=0 lib={'audio': {'lib': 'soundfile', 'version': '0.13.1', 'libav': None}}
  media_info present rows=72 sha256=580af382f4f1caf5cbb903e5b3de9392eb9321a3397196e2497686387e142401
```

Extract all three splits (`train`, `valid`, `test`): the probe fits on `train`, selects the grid point, its epoch
and the event postprocessing on `valid`, and scores `test`.

The probe always trains HEAR's 8 grid points, each with a sed_eval validation every 10 epochs, in a smoke run too:
the probe unit of `yavih plan smoke` (2 files per split) takes 5 to 15 minutes on 8 CPU cores, and the full probe
about 12 minutes on a GPU (`budget.probe_minutes_ref`).

## Gotchas

Bridge-side mistakes that pass validation:

- **Time-pooled tokens.** A CLS token or a mean over time carries no onset; give such tokens `t = -1` and expose
  per-frame tokens.
- **A coarse hop.** Onsets are scored within 200 ms and events last 0.1 s to a few seconds: a hop of 250 ms or more
  passes eligibility but cannot place onsets, and the decoder's 250 ms median filter then spans one frame (no
  filtering). HEAR's ceiling is 50 ms.
- **Wrong `t`.** `t` is the centre of the samples a token covers divided by `duration_s`, never its index times a
  nominal hop when the model's frames are offset (a window centred at 0.5 s gives its first token `t = 0.5 / 120`).
- **Patch tokens.** A spectrogram transformer with frequency x time patches emits several tokens per time step:
  give them the same `t` (the scorer averages them per time); different `t`s per frequency patch make frames of a
  single patch each.
- **Per-clip normalization** of the waveform or spectrogram with statistics of this file; use the model's recipe
  (`norm.source`). Batch statistics fail `bridge check` batch invariance.
- **Resampling.** The files are 44.1 kHz; a 16 kHz or 32 kHz model resamples itself and declares the resampler.
- **Extract `valid`.** It is a train-role split here (HEAR selects on it), not an unused one: a run without its
  features is refused (`E_SPLIT_MISSING`).
- **Pretraining leakage.** The mixtures are built from isolated recordings the organisers made in 2016; a model
  pretrained on the DCASE 2016 data (or on HEAR's tasks) has seen them.
- **Identical tokens between files.** The 72 mixtures are mixed over four background recordings (`dev_1`,
  `test_1`, `test_2`, `test_3`, 18 files each); where two files of one background hold no event their samples are
  identical, and so are the tokens of a bridge with a short context. `E_DEAD_ROWS` on a few rows of one background
  is this, not a bridge defect: validate on rows of several backgrounds (the smoke rows are chosen that way) instead
  of waiving it.
- **No synthetic bridge check.** `yavih bridge check <bridge> --bench dcase2016_sed --synthetic` is refused with
  `E_SYNTHETIC`: the core's synthetic check covers the core scorers only, not this folder's own. Check the bridge
  on the staged data (`yavih bridge check <bridge> --bench dcase2016_sed --out <profile.json>`; the data is 0.45 GB
  and fetched unattended). `yavih bench trial dcase2016_sed --synthetic --readout-fast` runs the folder's scorer on
  its own stand-in with its own test bridges, not yours.
