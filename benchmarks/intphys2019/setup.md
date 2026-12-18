# intphys2019 — setup

## Obtain the data
The labelled dev set of IntPhys 2019 is one public archive on CoML's own download server
(https://intphys.cognitive-ml.fr/download.html): no account, no form, `obtain.tier: auto`. The pinned upstream revision
(`source.revision`) is `dev.tar.gz of 2019-10-05, md5 6a72715007f2f3b0e9546bfa8d8fc39b`.

| file | bytes | md5 (as the page lists it) | sha256 |
|---|---|---|---|
| `dev.tar.gz` | 3 203 229 667 | `6a72715007f2f3b0e9546bfa8d8fc39b` | `441eebe09f6583a18dbcd9d2b6c6b5667c66bac99e3875622e0768dc22e16a0a` |

Everything lands under the `media_root` (`yavih config get intphys2019.media_root`; default `<data root>/intphys2019`):

```bash
yavih bench prepare intphys2019      # lists the steps
yavih bench prepare intphys2019 01   # download raw/dev.tar.gz (resumable; size, md5 and sha256 checked)
yavih bench prepare intphys2019 02   # extract it to dev/O1..O3/<scene>/<movie>/ (100 PNG frames, depth, masks, status.json per movie)
yavih bench prepare intphys2019 03   # encode each movie's 100 PNGs into video/<block>/<scene>/<movie>.mkv, lossless, verified pixel for pixel
yavih bench prepare intphys2019 04   # yavih bench verify intphys2019 --census
```

Disk: 3.2 GB for the download, 3.1 GB for `dev/`, 2.36 GB for `video/` (8.7 GB at the peak). The rows read only
`video/`; `raw/` and `dev/` may be deleted after step 04, but re-freezing the manifest (`make_manifest.py`) reads
`dev/`. Step 03 takes `--workers N` (default `YAVIH_CPUS`, else 4), `--rows N` (the first N rows) and `--verify`
(re-check existing videos); it needs `ffmpeg` on PATH.

The test set (hidden labels, scored only on the challenge server) and the possible-only training movies are not
used.

## Dependencies
None: `external` is empty; the probe env needs yavih core only.

Prepare-time tools: `curl`, `md5sum`, `sha256sum`, `tar` (steps 01-02); `ffmpeg` with the FFV1 encoder (step 03;
the recipe was pinned with ffmpeg `6.1.1-3ubuntu5`, and every output is verified against its PNGs, so another
version is accepted when it is lossless) and PyAV, numpy and Pillow (the yavih `[media]` extra) for its check.

Where the scoring code comes from (copied into the folder, nothing to install):

- headline and pair metrics, rung 3 (the reference implementation of the surprise evaluation):
  facebookresearch/jepa-intuitive-physics @ `302a2e821d908b4a8667e0c0e48fe733e43c9156` (CC BY-NC 4.0):
  `evaluation_code/evals/intuitive_physics/utils.py` (`get_breaking_points`, `get_matches`) and `eval.py`
  (`compute_metrics`, the "Filtered" row) into `vjepa_metrics.py`; `figures.ipynb` `get_average_acc` (best row per
  block, mean over blocks) into `vjepa_metrics.py` `best_row` / `block_mean`. The pairs are frozen in the manifest by
  `make_manifest.py` with the same functions.
- official error rates, rung 2 (the benchmark authors' scorer, not on PyPI): the IntPhys 2019 starting kit
  (`starting_kit.zip`, sha256 `e37aaf7da006b7657ae03f06c9ada88b9ac3f3b79bc88c7782390fa6d4c58569`) `score.py`
  `_score_relative` / `_score_absolute` into `intphys_score.py`.
- procedure (the bridge's defaults, not protocol), rung 3: jepa-intuitive-physics @ `302a2e8`
  `evaluation_code/evals/intuitive_physics/eval.py` `extract_losses` and `default_intphys.yaml`, described in
  `bridge_template.py`.
- readout: none (training-free).

## Input contract
One stream, `video`: each movie's 100 rendered frames (288 x 288 RGB) exactly as the archive's PNGs, packed by
step 03 into one lossless FFV1 Matroska at 15 fps (6.67 s). Decoding it gives the PNG pixels bit for bit; nothing
is resized, cropped, cut or re-timed. Guaranteed info keys: `duration_s`, `fps` (15), `n_frames` (100), `width`,
`height` (288), `container`, `bytes`. No facts: the bridge never sees the block, the label, the quadruplet or the
pair. The bridge decides the frames it reads, their size and normalisation, its windows and its context settings
(V-JEPA's are the template's defaults). The movie must be scored on its own: never compare it with its siblings.

```yaml
handed_over:
  video: >-
    the movie's 100 rendered frames (288 x 288 RGB, the archive's scene/ PNGs) as one lossless FFV1 video in
    Matroska at 15 fps (6.67 s), decoded pixel-identical to the PNGs; no depth, masks or labels
info:
  video: [duration_s, fps, n_frames, width, height, container, bytes]
facts: []
materialize:
  kind: png_frames_to_ffv1
  source_column: rel_frames
  output_column: rel_video
  fps: 15
  frames: 100
  tool:
    name: ffmpeg
    version_pin: "6.1.1-3ubuntu5"
    args: ["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-framerate", "15", "-start_number", "1",
           "-i", "{frames}/scene_%03d.png", "-map", "0:v:0", "-c:v", "ffv1", "-level", "3", "-g", "1",
           "-slicecrc", "1", "-pix_fmt", "bgr0", "-map_metadata", "-1", "-fflags", "+bitexact",
           "-flags:v", "+bitexact", "-an", "{out}"]
```

## Output contract
Not features: per movie the bridge returns `surprise`, `float16` or `float32` `[C, W]`, the model's own prediction
error for each of its `C` context settings (rows, the same order for every movie) and each of `W` sliding windows
(columns, in time order). One shape for every movie and finite values: extraction refuses a second shape
(`E_MEMBERS`) and any NaN or Inf (`E_FINITE`), so a bridge must return a finite surprise for every movie; the
scorer's own guards (`E_TARGETS`, `invalid_rate`) only see what extraction let through, and `invalid_rate` is 0.0 for
an extracted feature set. Higher means more surprised, so less plausible. V-JEPA's defaults give `C = 5` (context 2, 4, 6, 8, 10 frames) and `W = 17` (16-frame
windows, stride 2, over frames 0, 2, .., 96); `C = 1` is allowed. No positions, grid or time bins.

```yaml
shape: fixed
coordinates: media
target_frame: null
requires:
  pos: []
  streams: []
  grid: null
  t_bins: null
schema:
  surprise: {type: array, dtype: [float16, float32], shape: [C, W], stats: true}
```

## Prepare & verify
After steps 01-03, `yavih bench prepare intphys2019 04` (or `yavih bench verify intphys2019 --census`) reports
`manifest sha ok; labels ok; curation ok; ... status verified`, `dev present 360/360 missing_first10=[]`, read and
decode samples without failures, and writes the media-info table (360 rows, `n_frames` 100 each). Step 03 prints its
progress every 60 movies and ends with `video/: 360 movies ok {...}` (exit 1 and one `ERROR` line per failed movie
otherwise); rerun it with `--verify` to re-check the videos against the PNGs.

## Gotchas
- `yavih bridge check <bridge> --synthetic` stops with `E_SYNTHETIC` (the synthetic check covers the core readouts,
  not a folder's own scorer). Check a bridge on the staged data (`yavih bridge check <bridge> --bench intphys2019
  --out <profile>`) instead; the folder's stand-in run is `yavih bench trial intphys2019 --synthetic`.
- A model that only encodes has no surprise to return: `surprise` must be the model's own prediction error (or
  likelihood, reconstruction error) per window, not a distance between two of its embeddings that the bridge
  invents.
- A tied pair is scored wrong by `rel_acc`, never half right (strict `<`): watch `tie_rate`, typically from a
  float16 output that rounds two close values to one. The official `lr_*` does the opposite and counts a tied
  quadruplet as correct (`lr_tie_rate`), so a constant surprise reads `rel_acc` 0.0 and `lr_mean` 0.0, the best
  value of `lr_mean`.
- Do not read the four movies of a quadruplet together (no shared normalisation, no batch statistics across movies):
  the possible and impossible movies differ only after the event, and anything shared leaks the comparison.
  `bridge check` scrambles `row`, `clip_id` and `split` for that reason.
- The headline picks the best of the `C + 1` rows per block on the scored pairs, so a bridge with more context
  settings scores higher by selection alone; compare models at equal `C`. Every row's value for every block is in
  `per_row` of the run's `probe_fit.json` (the probe's seed directory, next to `result.json`).
- The kit's `dev/reference.txt` (other scene names, labels in a fixed order) does not describe this archive: the
  labels come from each movie's `status.json`, frozen in the manifest.
