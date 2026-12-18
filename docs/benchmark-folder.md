# Benchmark folder

A benchmark is a folder, and the folder is the only source of truth for its protocol: the rows, splits, contracts,
metrics, floors, controls, curation counts and changelog all live in it. This page is the normative reference for
what a folder holds, the `benchmark.yaml` schema, what `Benchmark.load` checks, the manifest and classes files, the
`Benchmark` API and how a name resolves to a folder, the README.md / setup.md contracts, and what `yavih bench lint`
checks.

Related pages: [contributing a benchmark](contributing-a-benchmark.md) (the steps to a new folder and its pull request), [bridge](bridge.md) (what a
`Sample` / `RawStream` hands over and the media facts), [hashing](hashing.md) (which keys enter `input_hash` and
`scoring_hash`), [readouts](readouts.md) (readout parameters and metrics), [validation](validation.md) (how
`output_contract` is checked), [configuration](configuration.md) (data roots).

## Folder layout

```
<name>/
  README.md             for people: the benchmark's page (header image, glance, task, data, scoring, figures, citation)
  setup.md              for the agent: obtain, dependencies, contracts, prepare & verify, gotchas
  benchmark.yaml        the machine-readable protocol
  manifest.csv.gz       the frozen rows (sha256 in benchmark.yaml)
  classes.csv           the label vocabulary, iff manifest.classes is set
  bridge_template.py    a Bridge skeleton to copy
  make_manifest.py      upstream metadata -> manifest.csv.gz + classes.csv, byte-identical re-freeze
  prepare/              numbered steps: 01_download.sh, 02_verify.sh, 03_materialize.py, ...
  eval.py              optional: folder metrics, targets, the authors' scorer (provenance, never hashed)
  reader.py             optional: replaces the generic reader (provenance, never hashed)
  conformance/
    expected.json       the conformance fixture: the scoring path's numbers at this protocol_version (bench conformance --record)
  tests/test_folder.py  the folder's own facts
  assets/header.png     the README header image (python -m yavih.headers) + header.src.sha256; committed, never in the wheel
  assets/preview.yaml   the README figures (python -m yavih.previews): preview.png, preview-<id>.png, <id>.gif + <id>.mp4,
                        preview.src.json; committed, never hashed or in the wheel
  preview.py            optional: figure kinds and an intervals hook of the folder's own (never hashed)
  notes/                optional local maintainer notes; ignored by git, so never in the folder's tree
```

| file | required | role |
|---|---|---|
| `README.md` | yes | The human page: header image, links, the generated "at a glance" block, the task, the data, how it is scored, citation ([contract](#readmemd-contract)). Nothing an agent needs lives in it. |
| `setup.md` | yes | The agent's first read ([contract](#setupmd-contract)). |
| `benchmark.yaml` | yes | The protocol ([schema](#benchmarkyaml)). |
| `manifest.csv.gz` | yes | Frozen rows; `manifest.sha256` is over the decompressed bytes. |
| `classes.csv` | iff `manifest.classes` | `index,name[,mid]`. |
| `bridge_template.py` | yes | The benchmark's streams, a `describe()` with a literal `"model"` and a `reading` in `a`/`v`/`av`/`t`, the `input` block to fill, `used` reporting, `TODO` markers and a "Preprocessing source" docstring slot for the model's own code. |
| `make_manifest.py` | yes | Re-freezes `manifest.csv.gz` / `classes.csv` byte-identically (through `yavih.freeze`: `gzip_bytes`, `csv_bytes`, `write_if_changed`, `class_balanced_subsample`) and writes the `manifest.upstream.curation` counts it applied. Its module docstring is the re-freeze recipe ([below](#make_manifestpy)), printed by `yavih bench show <name> make_manifest`. |
| `prepare/` | yes, non-empty | Prepare-time steps with expected sha256s: download, verify, index builders, materialization, target derivation. |
| `eval.py` | no | [Hooks](#evalpy-hooks) for the scoring side. |
| `reader.py` | no | [Folder reader](#readerpy) for what the yaml cannot express. |
| `tests/test_folder.py` | yes | Pins the folder's own facts (row counts, hashes, curation sums, reader smoke on synthetic media, docs). |
| `assets/header.png` | yes (lint warns `W_HEADER_MISSING`) | The README header image, rendered from the `header:` block, and `assets/header.src.sha256`, the sha256 of the HTML it was rendered from ([header image](#header-image)); committed in the folder and fetched with it, never in the wheel. |
| `assets/preview.yaml` | no (lint warns `W_PREVIEW_MISSING`) | The README figures and what they are drawn from ([figures](#figures)); the rendered files and `assets/preview.src.json` sit next to it. |
| `preview.py` | no | Figure kinds and an intervals hook of the folder's own ([design system](design-system.md#adding-a-kind)). |
| `notes/` | no | Local maintainer notes. The repository's `.gitignore` ignores `benchmarks/*/notes/`, so notes are never committed: they are not in the folder's git tree, a fetched folder, the catalog's tree id or the wheel. Unification candidates are listed by `yavih bench extensions`, not kept in notes. |

A folder is data plus scripts, never a Python package: there is no `__init__.py` in it or in `tests/`. `eval.py`,
`reader.py`, `make_manifest.py` and `bridge_template.py` are loaded by path. pytest runs with
`--import-mode=importlib`, so every folder's `tests/test_folder.py` is collected under a unique name. Run one folder's
tests with `python -m pytest "$(yavih bench path <name>)/tests" -q -p no:cacheprovider`.

The wheel ships no folder (the core only). A folder's shipped files, what `yavih bench files <name>` lists, are the folder, `prepare/` and `tests/`, minus `assets/`, bytecode and hidden files; a fetched folder is the whole git tree, `assets/` included (`notes/` is never committed). No shipped text file
of a folder (`*.md`, `*.yaml`, `*.yml`, `*.py`, `*.sh`, `*.txt` in the folder, `prepare/` or `tests/`) may name a
`notes/` path (`E_NOTES_LINK`). `yavih bench files <name>` lists the shipped files and `yavih bench show <name>
<what>` prints one (`readme`, `setup`, `yaml`, `template`, `eval`, `make_manifest`, `classes`, `conformance`, or a path
relative to the folder).

### make_manifest.py

The module docstring of `make_manifest.py` is the re-freeze recipe, for the person or agent who re-derives the
manifest: the public inputs and their pins (upstream revision, file sha256s), the outputs (byte-identical on re-run),
the curation it applies (exclusions, audits, the seeded train draw), and a `Usage::` block with the command lines,
`--check` among them (re-derive, compare with the committed files, write nothing). The argument parser takes its
description from it (`argparse.ArgumentParser(description=__doc__)`, or its first paragraph), so `--help` and
`yavih bench show <name> make_manifest` say the same. It is not repeated in README.md. `bench lint` reads the file
with `ast` only: no docstring is `E_MAKE_MANIFEST`, a docstring that never names `--check` is `W_MAKE_MANIFEST_DOC`.

### prepare/ steps

A numbered step is `prepare/<NN>_<name>.sh` or `.py`. `yavih bench prepare <name>` lists them and `yavih bench
prepare <name> <step> [-- args]` runs one (by number, name or file name) with `bash` or the current Python, in the
current directory, with `FOLDER=<folder>` and `YAVIH_BENCH=<name>` set. Helper scripts without a number (for example
`prepare/derive_targets.py`) may sit next to the steps. A step resolves data roots through `yavih config get
<name>.<root>`, never a hard-coded site path.

### eval.py hooks

All hooks are optional. Module scope imports only the standard library, numpy and yavih core (`yavih bench lint`
imports it with torch and the folder's `external` packages blocked); torch and the authors' packages are imported
inside functions. It may reuse the shared heads, trainer and `ProbeConfig`, or bring its own head, loss and training
loop through its `SCORER` ([extending through a folder](extending-through-a-folder.md)). Its source never enters a hash: the digest of its
normalized source is recorded as provenance (`folder_source.eval`), and its behaviour is pinned by
`protocol_version` and the folder's conformance fixture (`conformance/expected.json`, [conformance](conformance.md)).
An edit that moves the fixture's numbers is `E_CONFORMANCE_DRIFT` until `protocol_version` is bumped.

```python
SCORER: Scorer                      # the folder's own scorer (probe, stateless or direct; build_head / loss_fn for its own heads and losses), named after the folder; benchmark.yaml then says `scorer: <name>`
CODECS: dict[str, Codec]            # output types of the folder's own
READINGS: tuple[str, ...]           # readings of the folder's own (beyond a, v, av, t); also the readings a reading-routed score is checked under
BRIDGE_CHECKS: tuple[str | Callable, ...]  # bridge-check gates: library gate names (yavih.extract.LIBRARY_GATES) and gate(gc) callables
def eligible(view) -> list[str] | tuple[list[str], list[str]]           # an eligibility rule of its own, after the scorer's
METRICS: dict[str, MetricSpec]      # folder metrics; replacing a registry metric that applies to the scorer keeps its readouts/shape/kind (a name whose registry metric does not apply is free)
PROTOCOL_KEYS: frozenset[str]       # protocol keys this file consumes (must be present in `protocol`)
def targets(bench, split: str, rows: np.ndarray) -> np.ndarray            # replaces the readout's target construction
def score(bench, split: str, rows: np.ndarray, outputs, targets) -> dict  # the external scorer for its METRICS
def join(bench, results: dict) -> dict                                    # cross-reading join for `report --join`
```

`score` may also declare a `reading` parameter (`def score(bench, split, rows, outputs, targets, *, reading)`):
the probe then passes the run's `describe()["reading"]`, for a scorer that routes by reading (vggsounder scores
the `a` reading on the package's `a` and `a only` sets, `v` on `v` and `v only`, `av` on `av`). A scorer returns
`None` for a metric it names that does not apply to this configuration; `result.json` records it as `null`
([results](results.md)). A folder metric's `MetricSpec.description` says what computes it (an external package's
own metric name and definition). `join` may return `table: {header, rows, notes}`, the compact view `report`
prints in md instead of every key (the rest under `--detail`).

Only the authors' code released as a wheel on PyPI is imported: every call into it goes through
`yavih.external.require(name, pip, version_pin)` with the matching `benchmark.yaml` `external` entry, whose `pip` is
`pip install <name>==<version>`. Anything else (a repository installed from a git URL, scripts, a notebook, a
non-official implementation) is copied into the folder, as much as the benchmark needs, each copied file starting with
a comment that names the repository, the commit, the upstream path and the changes ([grounding the evaluation](contributing-a-benchmark.md#grounding-the-evaluation));
setup.md "## Dependencies" says what was copied from where. `nyuv2_depth` (`probe3d_metrics.py`) is the example.

### testing.py

An optional `testing.py` (imported like `eval.py`, torch-free at module scope) gives `yavih bench trial --synthetic` a
stand-in of the folder's own: `make_stand_in(work, real, *, n_eval, n_train) -> folder` and, when the core test bridges
cannot encode its labels, `write_bridge(path, kind, *, D, bench_folder) -> path`
([extending through a folder](extending-through-a-folder.md#a-stand-in-of-the-folders-own)).

### reader.py

Without a `reader.py`, `Benchmark.reader` iterates through the generic `yavih.sample.iter_samples`, which builds each
`Sample` from the yaml (see [bridge](bridge.md)). A folder may ship a `reader.py` exporting

```python
def iter_samples(bench, split, rows, batch_size, canaries, canary_seed, *, shard=None, roots=None) -> Iterator[Sample]
```

It replaces the generic reader, imports only yavih core, must accept `shard=(i, n)` (per-shard canaries; `bench
lint` check `reader`); its normalized-source digest is provenance (`folder_source.reader`), never identity. No
packaged folder ships one.

## benchmark.yaml

`yavih.benchmark.load_yaml(path)` parses the file into a frozen `BenchmarkSpec`. Unknown keys at any level are an
error (`SchemaError`). Keys are required unless the comment says optional. Which blocks are hashed, and on which side,
is in [hashing](hashing.md); in short, `aliases`, `title`, `capability`, `header`, `changelog`, `source`, `obtain`, `budget`,
`data` and `manifest.upstream` are never hashed, and the hashed blocks enter through typed views that leave prose
(`input_contract.handed_over`, `external[].used_for`) and display settings (`metrics.table`) out. No source file is
hashed: `eval.py` / `reader.py` are provenance, their behaviour is `protocol_version` + the conformance fixture.

```yaml
schema_version: 3                  # int, == yavih.versions.BENCHMARK_SCHEMA_VERSION (2: `yavih bench migrate`)
name: k400                         # [a-z0-9_]+, == the folder's directory name
aliases: []                        # list of [a-z0-9_]+; Benchmark.load(alias) resolves here; not hashed
title: Kinetics-400 action recognition   # one line; bench list / bench info and the benchmarks index
capability: [visual]               # optional for the loader, required by bench lint; not hashed; see "Capability"
core: ">=1.1,<2"                   # PEP 440 specifier of the yavih core releases that can load and score the folder; optional for the loader, required by bench lint; not hashed; checked at load (E_CORE_VERSION); the catalog index and `yavih bench fetch` pick a revision by it
header:                            # optional for the loader, required by bench lint; not hashed (README header image)
  name: Kinetics-400                # the display name
  title: The Kinetics Human Action Video Dataset   # the paper title
  venue: "Kay et al. · arXiv 2017"  # "authors · venue year"
  abstract: "..."                   # two or three neutral sentences on the data and the task, at most 60 words
  chips: [...]                      # optional: 1 to 6 strings of at most 40 characters that replace the derived chips
scorer: clf                        # a registered scorer: clf | seq | grid | box, or the folder's own (eval.py SCORER; yavih.readouts.registry)
protocol_version: 1                # int >= 1, == the newest changelog entry's version
changelog:                         # non-empty, newest last, strictly increasing versions; the version record
  - version: 1
    date: "2026-10-12"
    reason: "..."
    invalidates: true              # true when a number under the previous version is void under this one
    protocol_hash: "<64 hex>"      # optional per entry; required on the newest by bench lint (see "Changelog hash keys")
    input_hash: "<64 hex>"         # optional per entry; required on the newest by bench lint
    supersedes: []                 # optional: earlier protocol hashes of this version
    supersedes_input: []           # optional: earlier input hashes whose feature sets stay valid

source:                            # provenance; not hashed
  kind: torrent                    # public_url | torrent | manual_portal | private_mirror | derived
  urls: ["https://..."]            # list[str]; may be empty
  licence: "..."
  revision: null                   # optional str, non-empty: the pinned upstream release; setup.md "## Obtain the data" quotes it
  bytes: 157300000000              # optional int: the full upstream download
  sha256: {}                       # optional: upstream file name -> sha256
  notes: "..."                     # optional: one paragraph

obtain:                            # optional for the loader, required by bench lint; not hashed
  tier: auto                       # auto | manual-download | needs-licence | needs-data-owner | site-only
  how: "one line: what a user does to get the data"

budget:                            # used by bench list/info and plan; not hashed
  clips: {train: 20000, val: 13492}      # split value -> rows; bench lint: equal to the frozen rows of every read split
  media_gb: 20.2                         # media the frozen manifest touches once staged
  extract_min_per_1k_clips_ref: 1.2      # reference GPU minutes per 1000 clips
  probe_minutes_ref: {clf: 20}           # readout -> minutes; must hold an entry for `readout`

manifest:
  file: manifest.csv.gz            # gzip of a UTF-8 CSV
  sha256: "<64 hex>"               # over the DECOMPRESSED bytes
  classes: classes.csv             # str | null; required for single/multi/multi_sets/segments, null for box/none
  classes_sha256: "<64 hex>"       # set iff classes is set
  key: clip_id                     # the row key column (unique)
  label:
    column: label                  # str | null; null iff kind none; for multi_sets the TRAIN label column (or use train_set)
    kind: single                   # single | multi | multi_sets | box | segments | none; must be one the readout scores
    sep: ";"                       # optional, default ";": separator inside multi-label cells
    class_key: name                # optional, default name: name | mid | index (which classes.csv column cells match)
    sets: null                     # multi_sets only: {set_name: [columns]} unioned per row; set names [a-z0-9_]+
    train_set: null                # multi_sets only: the set holding TRAIN targets; null = `column` holds them
    allow_unknown: false           # optional: drop label tokens not in classes.csv (counted) instead of failing
    empty_ok: false                # optional: an empty label cell means "no labels" instead of failing
  columns:                         # every other manifest column, typed; key, split and label columns are implicit
    rel_media: {type: str, role: media, stream: video}   # type str|int|float|json; role media|cell|extra|label_aux
    offset_bin: {type: int, role: extra}                 # `stream` (a name or a list) only with role media
  upstream:                        # optional for the loader; bench lint requires `curation`; not hashed
    draw: "..."                    # optional str: how protocol.train_draw was drawn, in words (hashed parameters: cap/seed/balance)
    source: "..."                  # the file the rows were frozen from
    sha256: "..."
    rows: 254110
    note: "..."                    # optional
    upstream_files: {}             # optional: name -> sha256 of every file make_manifest.py read
    curation:
      total_upstream: 254110
      per_split: {train: {listed: 20000, staged: 20000, missing: 0}, val: {listed: 13492, staged: 13492, missing: 0}}
      excluded: {}                 # reason -> count
      short_clips: 0               # optional: media shorter than protocol.clip_seconds at freeze time (a fact)
      leakage_audit: null          # optional: {against: "<what>", excluded: n}
      # invariant: sum(per_split.*.listed) + sum(excluded.*) == total_upstream

splits:                            # every manifest split value in exactly one role
  train: [train]                   # rows the probe trains on (its selection rows are carved from these unless `validation` is given)
  eval: [val]                      # scored, never trained on
  # validation: [dev]              # optional (clf): rows the probe selects its epoch on, when the dataset ships a validation
                                   #   split; every train row then trains. Extracted like train, never scored (readouts.md)
  floor: []                        # optional: scored with the same probe as a validity floor
  folds: null                      # optional: cross-validation values (>= 2), each held out once; train and eval then empty
  unused: []                       # optional: present in the manifest, never read
  min_eval_coverage: 0.95          # optional, in (0, 1]: the probe refuses below it unless --allow-low-coverage

fields:                            # name ([a-z][a-z0-9_]*) -> what each row hands the bridge
  video:
    storage: file                  # file: stored bytes under a data root -> Sample.streams[name]
    kind: video                    # video | audio | image (media: header facts, rules); array (.npy/.npz/.safetensors: info container, bytes,
                                   #   dtype, shape, n_arrays; RawStream.arrays(); pickles refused); or any [a-z][a-z0-9_]* (opaque:
                                   #   bytes + path; info only container, bytes)
    media_column: rel_media        # str or {split value | role: str}; a manifest column with {role: media, stream: <this>}
    root: media_root               # str or per split; a key of data.roots
    layout: dir                    # optional, default dir: dir | tar_index | parquet | npy_rows (per split allowed)
    layout_params: {}              # optional; per layout, may be per split. parquet: {column, struct_field?, ext?}
  # layout parquet (an HF dataset's files, read in place; the `hf` extra): each media cell is "<file>#<row>", the row
  # within that file; `column` holds the bytes, `struct_field` picks them from a {bytes, path} struct (an HF Audio or
  # Image feature), `ext` names the container when the bytes carry no name. Only that column of the row's row group is
  # read; presence is the file's row count, the fingerprint reads the row group's column chunk.
  # layout npy_rows (one [n, ...] array for the whole dataset: point clouds, spectrograms, embeddings): each media cell is
  # "<file>.npy#<row>", handed over as the .npy bytes of that row alone (container npy); usually with kind array.
    required: true                 # optional: false = an empty or missing media cell does not make the row missing
  # Two streams may read the same media cell (one mp4 handed over as `video` and `audio`).
  caption:
    storage: cell                  # cell: a typed manifest column handed over as is -> Sample.cells[name] (a private copy)
    kind: text                     # [a-z][a-z0-9_]*: what the value means (text, options, point_query, ...)
    column: caption                # a manifest column {type: str|int|float|json, role: cell, field: caption}
  # input_contract.handed_over names every field; input_contract.info only the file fields (a cell has no media facts).
  # At least one field; it may be a cell alone (a text-to-audio benchmark hands over a caption and no file).

targets: null                      # present iff the readout takes labels from targets (grid); then label.kind is none
  # train: {kind: dense_depth, source: derived_file, root: derived_root, file: train_depth_224.npy, sha256: "<64 hex>",
  #         index_column: null}    # one entry per read split; index_column maps manifest rows to memmap rows

data:                              # not hashed; resolved by yavih.config (see configuration.md)
  roots:                           # name ([a-z][a-z0-9_]*) -> root
    media_root:
      default: "${data.root}/kinetics400"   # ${data.root}: the site root; ${datasets.<name>}: a shared dataset
      description: "{train,val}/<class>/*.mp4"   # optional
      prepare_only: false          # optional: read only by prepare/ and make_manifest.py, never by the reader
      hf:                          # optional: the Hugging Face revision `yavih bench snapshot` downloads into this root
        repo: owner/name           #   (and stamps: `.yavih_hf.json`); bench verify / doctor report it (`W_SNAPSHOT`).
        revision: <40-hex commit>  #   Must equal source.revision when that is set. Provenance only: never hashed.
        repo_type: dataset         #   optional: dataset (default) | model
        allow_patterns: ["*.tar"]  #   optional: only these files
  tar_index: null                  # path of index.json under a root; required iff a stream uses a tar_index layout
  derived: {}                      # optional: file -> sha256 of what prepare/ produces

input_contract:                    # what the reader hands over; setup.md "## Input contract" ends with a copy
  handed_over:                     # exactly the stream names, one non-empty sentence each
    video: "the Kinetics-400 mp4 exactly as stored; nothing decoded, cut or resized"
  info:                            # exactly the stream names: RawStream.info keys guaranteed non-null on every row
    video: [duration_s, fps, width, height, container, bytes]   # from the media-fact vocabulary of the stream's kind
  facts: []                        # top-level protocol keys copied into every Sample.meta["facts"] (label facts, never a label)
  materialize: null                # null, or the folder's pinned prepare-time transform the label requires:
  # materialize:
  #   kind: av_offset_mux          # [a-z0-9_]+: the folder recipe's name; its prepare/ script interprets the other keys
  #   offset_column: offset_seconds        # a key ending in _column names a declared manifest column
  #   source_columns: {video: rel_video, audio: rel_audio}   # ending in _columns: a mapping or list of declared columns
  #   pivot: 1.0                   # any other recipe key: JSON values
  #   tool: {name: ffmpeg, version_pin: "...", video_args: [...], audio_args: [...],
  #          pins: {libx264: {value: "...", probe: ["{tool}", ...], match: "<regex>"}}}   # every argument pinned
  #   no output sha256: re-encoded bytes differ between hosts, so the recipe is the pin (`outputs` is refused);
  #   a per-row record of a site's own files stays at that site, never shipped

output_contract:                   # checked by validate (validation.md); setup.md "## Output contract" ends with a copy
  shape: fixed                     # one value per key per row (a feature matrix: one (N, D) per feature set);
                                   # `sequence` for a streaming benchmark (one recording per row; streaming.md)
  coordinates: media               # pinned: pos (t, y, x) in media coordinates
  target_frame: null               # "full_frame" iff the readout is grid or box, else null
                                   # optional `isolation: {key: [stream, ...]}` with a declared schema: each key may
                                   # depend on the listed file streams only (bridge check's `isolation` gate, E_MODALITY_LEAK)
  requires:
    pos: []                        # subset of [t, y, x]
    streams: []                    # declared stream names that must appear as tags among tokens with pos
    grid: null                     # grid/box: {h, w, min_cell_coverage in (0, 1]}; required by those readouts
    t_bins: null                   # seq: scored seconds that must hold >= 1 token; required by seq
    annotated_frame: null          # optional: {fact, stream, tol_s}; fact in input_contract.facts and a number in
                                   #   protocol; stream a video stream; tol_s > 0
  schema: null                     # optional: what a bridge returns per row, {key: {type: <codec>, ...}} (codecs.md);
                                   #   absent = the feature matrix; requires must be empty without feat/pos
  sampling: optional               # optional: optional | required (the bridge generates: describe()["sampling"])

external: []                       # original-author packages eval.py calls; never yavih dependencies
  # - name: vggsounder             # import name, unique
  #   pip: "pip install --no-deps vggsounder==1.0"   # a full `pip install ...` command; setup.md repeats it verbatim
  #   version_pin: "1.0"           # importlib.metadata.version(name) must equal it at call time
  #   used_for: "..."

protocol:                          # label facts only, JSON values (finite numbers); constrains nothing the bridge does
  clip_seconds: 10.0               # number > 0 | null: nominal media duration (a fact; never used to cut or pad)
  train_draw:                      # null when uncapped
    cap: 20000
    seed: 0
    balance: class                 # class | first_label | session | null; the draw's description is manifest.upstream.draw
  views: none                      # none | rows: whether several rows derive from one source clip
  # holdout_groups: [recording]    # optional (clf): manifest columns whose equal values mark rows the probe holds out together
                                   #   when it carves its selection rows from train (readouts.md, "Selection rows")
  # Every other key is a per-benchmark label fact and must be consumed: named by a resolved metric, by the
  # readout, by eval.py PROTOCOL_KEYS, or by input_contract.facts. target_region, when present, is
  # [y0, x0, y1, x1] in full-frame fractions with 0 <= y0 < y1 <= 1 and 0 <= x0 < x1 <= 1.

metrics:                           # names: yavih.metrics registry overlaid by eval.py METRICS (readouts.md)
  headline: acc                    # in `list`; the metric the report sorts on (in its `higher_is_better` direction)
  list: [acc, n_eval]              # non-empty; kinds metric | disclosure; result.json[metrics] holds exactly these
  table: [acc]                     # optional: the report's default markdown metrics, a subset of `list` holding the
                                   #   headline; the rest are in json / csv and under --detail (absent: all of `list`)
  floors: [acc_floor]              # kind floor; may be [] (no floor: nothing greys a row, e.g. vggsounder)
  controls: []                     # kind control
  chance: {acc: 0.0025}            # keys in `list`; may be {}
  ci: {acc: binomial}              # keys in `list`: binomial | bootstrap_clip | pooled_binomial | null, admissible for the metric
  bootstrap: {samples: 2000, seed: 0}    # optional; required when a ci is bootstrap_clip
  aggregation: null                # required iff splits.folds: {over: folds, report: [mean, pstd, per_fold], ci?: <kind>}
  notes: ["Over 2 000 rows the CI is about ±0.02: gaps below 0.015 at one seed are unresolved."]
                                   # optional, never hashed: how to read the numbers (floor values, noise, the smallest
                                   #   gap that means something); one string or a list of at most 16, each at most 400
                                   #   characters; printed by `yavih bench info` (`note:` lines) and the report

readout_params: {}                 # keys exactly the readout's: clf {}; seq {T}; grid {h, w, out, visual_stream};
                                   #   box {grid, visual_stream, conditioning_stream, shuffled_control, shuffle_seed}
```

### Migrating a schema-2 folder

Schema 3 renamed `streams:` to `fields:` (every 1.0 entry gains `storage: file`) and `readout:` to `scorer:`. A
schema-2 file is refused with a pointer to `yavih bench migrate <folder> [--write]`, which rewrites the yaml text
keeping its comments and checks that the rewritten folder computes the hashes its changelog records: the hashed
view of `fields` drops `storage: file` (`hashing.fields_view`), so no hash moves.

### What Benchmark.load validates

`load_yaml` checks everything that can be checked from the yaml and the folder's `eval.py`; `Benchmark.from_dir`
then checks the folder files. Neither touches media or derived files; `yavih bench verify` does.

From the yaml (`SchemaError`, exit 1):

- the schema: unknown and missing keys at every level, types, enums, 64-hex digests, `schema_version`;
- `name` and `aliases` match `[a-z0-9_]+`, no alias equals the name; `readout` is registered;
- `changelog`: strictly increasing versions, newest last, newest `version == protocol_version`;
- `source.revision` non-empty when present; `obtain` (when present) has a known tier and a non-empty `how`;
- `capability` (when present) is a non-empty list of distinct ids of `yavih.suites.CAPABILITIES`; an unknown id is
  refused with the vocabulary in the message;
- `budget.clips` keys are declared split values, `budget.probe_minutes_ref` has the benchmark's readout;
- `manifest`: `classes` / `classes_sha256` both set or both null and present exactly for the label kinds with
  classes; the label rules of the schema above; media columns name declared streams; the key, `split` and label
  columns are not redeclared; `segments` needs `event_start` / `event_end` as `{type: int, role: label_aux}`;
- `splits`: every value assigned once; `folds` (at least two) excludes `train` / `eval`, otherwise both are non-empty;
- `streams`: for every read split, `media_column` resolves to a `manifest.columns` entry with `role: media` naming
  this stream, `root` is in `data.roots`, the layout is known and its `layout_params` valid;
  `data.tar_index` set iff a `tar_index` layout is used;
- `targets` present iff the readout takes labels from targets (then `label.kind: none`), one per read split;
- `manifest.label.kind` is one the readout scores;
- `protocol`: JSON values only; the fixed keys present; `target_region` valid; every per-benchmark key consumed
  (an unknown key is refused) and every key a metric or `eval.py` declares present;
- `input_contract`: `handed_over` and `info` keyed by exactly the stream names, `info` keys in the media-fact
  vocabulary of the stream's kind ([bridge](bridge.md)), `facts` are top-level protocol keys, the `materialize`
  envelope;
- `output_contract`: `shape: fixed` (or `sequence` with a `stream` block and exactly `yavih.codecs.STREAM_SCHEMA`:
  [streaming benchmarks](streaming.md)), `coordinates: media`, `target_frame: full_frame` iff the readout is `grid` or
  `box`, the `requires` rules the readout declares, `annotated_frame` cross-references; an optional `isolation`
  (keys of the declared `schema`, each with a non-empty list of the benchmark's streams, never all of them);
- `external`: four non-empty strings per entry, unique names, a non-empty list requires `eval.py`, and every metric
  computed by an external package names a declared entry;
- `metrics`: every name resolves (registry or `eval.py` `METRICS`) with the right kind and is allowed for the
  readout; no name in two lists; `headline`, `chance` and `ci` keys in `list`; `table` (when present) a non-empty
  subset of `list` holding the headline; ci kinds admissible; `bootstrap` and `aggregation` rules;
- `readout_params`: exactly the readout's keys, `*_stream` values are declared streams, and the readout's own
  cross-checks;
- `eval.py` imports, `METRICS` is a `dict[str, MetricSpec]` and `PROTOCOL_KEYS` a `frozenset[str]`.

From the folder (`UnknownBenchmark` / `SchemaError`, exit 1; `ManifestError`, exit 2):

- the folder holds `benchmark.yaml` and `name` equals the directory name;
- a fetched folder whose files differ from the tree its lock records loads with a warning (`W_FETCHED_MODIFIED`;
  `yavih bench fetch --refresh` restores it, [catalog](catalog.md));
- `manifest.csv.gz` exists, decompresses, and its decompressed sha256 equals `manifest.sha256`; `classes.csv`
  exists, matches `classes_sha256` and follows its rules;
- the manifest header is exactly key, `split`, label columns and declared columns, plus yavih's annotation columns
  where the folder has them (`smoke`: `1` on the rows of the smoke run, else empty); no duplicate, nothing else
  undeclared;
  every row has the header's width; keys are unique and match the charset; every split value has a role; every read
  split has rows; required media cells are non-empty, match the charset, are relative and contain no `..`; typed
  cells parse; every label cell parses against `classes.csv` (unknown tokens only with `allow_unknown`, empty cells
  only with `empty_ok`); `single` / `segments` cells hold exactly one class; boxes are `x1|y1|x2|y2`; segments need
  `0 <= event_start < event_end`;
- `protocol.background_index`, when present, indexes `classes.csv`.

Load then computes `manifest_hash`, `input_hash`, `scoring_hash` and `protocol_hash` from the yaml, the manifest,
`reader.py`, `eval.py` and `yavih.versions` only (identical in the model env and the probe env), and registers the
folder's changelog hashes with `yavih.hash_history`.

### Changelog hash keys

Each `changelog` entry may carry four optional hash keys, each a 64-hex digest. The changelog is outside every hashed
payload, so a folder recording its own digests is not circular.

| key | meaning |
|---|---|
| `protocol_hash` | The `protocol_hash` this version computes. Required on the newest entry. |
| `input_hash` | The `input_hash` this version computes. Required on the newest entry. |
| `supersedes` | Earlier protocol hashes that denote this same version (a hash-schema bump, a refactor). Their results are this version's: `report.migrate` maps them to this entry's `protocol_hash`. |
| `supersedes_input` | Earlier input hashes whose feature sets stay valid (an input-side edit that hands the bridge exactly the same thing). |

`yavih bench lint` (check `hashes`, code `E_CHANGELOG_HASH`) requires the newest entry to record the computed
`protocol_hash` and `input_hash`, and its message names the exact lines to write; `yavih bench new` writes both
hashes for the scaffold, and records its conformance fixture for the copied protocol (or copies `--like`'s fixture
with the scaffold's identity fields and `recorded_with.copied_from` when the package that protocol needs is absent;
the command says which). When to bump `protocol_version` and when to list an old hash under `supersedes`, and how
`yavih.hash_history` follows these lists across folders: [hashing: migration](hashing.md#migration).

## Manifest and classes

### manifest.csv

`manifest.csv.gz` is a gzip of a UTF-8, RFC 4180 CSV with a header. `make_manifest.py` writes it in a fixed column
and row order through `yavih.freeze` (no file name, `mtime=0`, level 9, `\n` line ends), so a re-freeze is
byte-identical.

- The key column (`manifest.key`, `clip_id` in every packaged folder) is unique, charset `[A-Za-z0-9_.#:-]`, never `/`.
- `split` (str) is required; every value is assigned to one role in `splits`.
- Media columns (`role: media`) use charset `[A-Za-z0-9_.#:/-]` and hold relative POSIX paths or tar-index keys.
- Multi-label cells join tokens with `manifest.label.sep` (CSV-quoted as needed).
- Box cells are `x1|y1|x2|y2` in fractions of the full original frame.
- Segment rows carry integer `event_start`, `event_end` seconds.
- `smoke` is the one column a folder does not declare: an annotation for yavih's own tools, `1` on the rows of the
  smoke run and empty elsewhere ([below](#smoke-rows)).

#### Smoke rows

`yavih plan smoke` runs the whole chain, from extraction to the report, on a few rows of the benchmark, to find out
whether everything works before the full run is paid for ([execution](execution.md#the-smoke-run-plan-smoke)). Which
rows those are is the folder's to say, because only its author knows what the benchmark's arithmetic needs:

- a few rows of **every split that is read** (train, eval, floor, every fold): the loader refuses a manifest whose
  `smoke` column leaves one out;
- in a split a readout is trained on, rows of **two classes at least** (lint warns `W_SMOKE_ONE_CLASS` otherwise);
- one row for each thing the scorer treats differently: a multi-label row, a row with no event, a row of each
  stream combination, the special cases its code branches on;
- **few**: a smoke run should take minutes. A metric per condition does not need a row per condition, since a group
  the smoke rows miss is reported as not covered, not as a failure
  ([results](results.md#partial-rows)); lint warns `W_SMOKE_LARGE` above 256 rows in a split.

`make_manifest.py` writes the column, so that a re-freeze marks the same rows:
`yavih.freeze.smoke_marks(splits, groups)` marks, within each split and in manifest order, rows until every group
(a class, a condition, a fold) has one, up to 32 per split. The column is outside every hash
([hashing](hashing.md#manifest_hash)): adding it to a shipped folder, or choosing other rows later, changes
`manifest.sha256` and nothing else. A manifest without it still has a smoke run, on the first 32 rows of each split
(`W_SMOKE_MISSING`).

`Benchmark.manifest(split=None)` returns a `Manifest` in file order filtered to the split: `row` (0-based within the
split), `clip_id`, `splits`, `label_ids` (`int | None` for single/segments, `list[int]` for multi and multi_sets
train targets, `None` for box/none), `label_sets` (multi_sets), `media` (`{stream: cell}`), `media_key`, `extra`
(every declared column, typed), `boxes` (`float32 [n, 4]`), `segments` (`int64 [n, 2]`) and `file_row`. `media_key`
is equal for rows with identical media cells; it feeds only `E_DUPLICATE_CLIPS` and the member record. The bridge
never sees labels, the manifest or the media key.

Labels a CSV cell cannot hold (dense depth) come from `Benchmark.targets(split) -> TargetReader` (numpy only): it
memmaps `targets[split].file` under its root, verifies the sha256 once (cached in the data status file), and exposes
`rows(idx)`, `shape`, `dtype` in manifest row order (through `index_column` when set). It raises `NoTargets` for
readouts whose labels are manifest cells and `DataNotReady` when the file is missing.

### classes.csv

`index,name[,mid]` with a header; `index` contiguous `0..n-1`, `name` non-empty and unique, `mid` non-empty and
unique when present, at least one class. The `index` column is the only logit vocabulary.

### manifest_hash

```
manifest_hash = sha256(b"manifest-2:" + content(manifest.csv).hex + b"\nclasses:" + (content(classes.csv).hex | "none"))
```

over the content of the two files, not their bytes: each is read as csv and hashed in one canonical form, so its
formatting never matters, and the manifest's annotation columns (`smoke`) are left out
([hashing](hashing.md#manifest_hash)). It enters `input_hash` together with `manifest.key` and `manifest.columns`;
`manifest.label` enters `scoring_hash` ([hashing](hashing.md)).

## Benchmark API

```python
class Benchmark:
    @classmethod
    def load(cls, ref: str, *, data: dict | None = None, fetch: bool = False) -> Benchmark
    @classmethod
    def from_dir(cls, path, *, data: dict | None = None) -> Benchmark
    name: str; spec: BenchmarkSpec; folder: Path
    manifest_hash: str; input_hash: str; scoring_hash: str; protocol_hash: str; hashes: ProtocolHashes
    def manifest(self, split: str | None = None) -> Manifest
    def n_rows(self, split: str) -> int
    def classes(self) -> list[dict]; num_classes: int
    def roles(self) -> dict[str, list[str]]      # {"train": [...], "eval": [...], "floor": [...], "folds": [...]}
    def reader(self, split, *, shard=None, batch_size=1, rows=None, canaries=0, canary_seed=0, align=None) -> Iterator[Sample]
    def sample(self, split: str, row: int) -> Sample
    def targets(self, split: str) -> TargetReader
    def resolved_roots(self) -> dict[str, str]
    def data_status(self, *, refresh: bool = False) -> DataStatus
    def media_info(self) -> MediaInfoTable | None
    def view(self) -> BenchmarkView
    def probe_module(self)                       # the folder's eval.py as a module, or None
```

- `data` overrides data roots for this instance ([configuration](configuration.md)); `fetch=True` fetches a name
  that resolves nowhere from the catalog first (`yavih bench fetch`; [resolution order](#resolution-order)).
- `reader` yields the `Sample`s of a row range or of shard `(i, n)`, then the shard's canaries; it refuses `unused`
  splits. It delegates to `reader.py` when present, else to `yavih.sample.iter_samples`. Sharding and canaries:
  [execution](execution.md) and [bridge](bridge.md).
- `data_status` returns presence per split, `media_fingerprint`, the resolved roots, the last `bench verify` stamp
  and the census sha256, cached in `$YAVIH_HOME/data_status/<name>-<roots digest>.json` and reused while
  `manifest_hash` and the roots are unchanged.
- `media_info` is the site census `$YAVIH_HOME/media_info/<name>-<manifest_hash12>.jsonl.gz`, or `None` when absent.
- `view` is what a bridge receives: name, aliases, readout, `protocol_version`, `protocol_hash`, `input_hash`,
  `{stream: kind}`, both contracts and the facts; no manifest, labels, splits or roots.

### Resolution order

`Benchmark.load(ref)` (and every `yavih bench` command) resolves `ref` to a folder in this order; the first match wins:

1. an existing directory path holding `benchmark.yaml` (a `ref` containing `/` is only tried as a path);
2. the project's benchmarks directory (`yavih-bench/benchmarks/<ref>`, or `[project] benchmarks`): a project's own
   folders and the fetched ones its committed `benchmarks.lock` records, so the lock decides what a project loads;
3. `$YAVIH_HOME/benchmarks/<ref>` (where `yavih bench fetch` puts a folder outside a project);
4. the repository folder `benchmarks/<ref>` when yavih runs from a source checkout (an installed wheel ships none);
5. the directories of `$YAVIH_BENCH_PATH` (colon-separated, first wins; each is a benchmark folder or holds benchmark
   folders), then pip-installed benchmark packs: entry-point group `yavih.benchmarks`, value `"pkg.module"`, whose
   package directory is a benchmark folder or holds benchmark folders (read as data, never imported);
6. an alias declared by any of the folders above.

A folder from 5 never shadows a repository folder's name. When a name exists in more than one location, the first
loads; `yavih bench fetch` and `yavih bench list` report the others (`W_FETCH_SHADOWED`). A name that resolves nowhere is a catalog benchmark not
fetched yet: `yavih bench fetch <name>` brings it, verified against the index and recorded in the lock
([catalog](catalog.md)).

## README.md contract

README.md is the benchmark's page for people, rendered on GitHub: a reader deciding whether the benchmark is for them
sees the task, the data and how it is scored, with figures. **Nothing an agent needs lives in README.md**: facts
derivable from the yaml are printed by `yavih bench info <name>` and `yavih bench show <name> yaml`; floor values and
noise guidance are `metrics.notes` (printed by `bench info` and the report); the re-freeze recipe is the
`make_manifest.py` docstring (`yavih bench show <name> make_manifest`); transcription and dependency facts are in
setup.md. How to write the page (audience, tone, a worked example, which figure per task): [writing a
README](writing-a-readme.md).

No H1 (the header image carries the name); in this order:

1. the header image, alone on the first line: `![<header.name>](assets/header.png)`;
2. the links line: `[Paper](…) · [Homepage](…) · [Dataset](…) · [Licence](…) · [setup.md](setup.md)`, whichever
   exist (it must hold `(setup.md)`);
3. the generated "at a glance" block, between its markers
   `<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance <name> --write) -->`
   and `<!-- yavih:glance end -->`, before the first `##`: task, modality, size, headline, readings, data, licence
   and protocol, rendered from the folder's yaml (`python -m yavih.doctables --glance <name> --write` writes it;
   never edit it by hand);
4. exactly these `##` sections:

| heading | required | answers |
|---|---|---|
| `## The task` | yes | What a model is asked to do, in human terms, with the main figure `![…](assets/preview.png)` and, where the data moves, `![…](assets/clip.gif) · [mp4](assets/clip.mp4)`. |
| `## The data` | yes | What the recordings are and where they come from, the official splits in prose, the licence in words. |
| `## How it is scored` | yes | The metric and why it fits; chance and the floor in words; what is *not* this benchmark (variants, aliases, near-misses). |
| `## Reference numbers` | no | Published numbers with their citation, and why they are (not) comparable to a frozen-feature probe; only right before Citation. |
| `## Citation` | yes | BibTeX of the paper(s) in a fenced `bibtex` block, and of the annotation source where it differs. |

A page of 60 to 120 lines reads well. There is no changelog, history or checklist section: the `benchmark.yaml`
`changelog` is the version record. A `protocol_hash` printed in README.md must be a prefix of the current one.
`bench lint` checks the structure only (`E_README`, `E_README_GLANCE`, `E_README_HASH`, `W_README_ASSET`), never the
wording.

**Legacy READMEs.** The packaged folders still carry the earlier shape (`## Description`, `## Citation`, `## In
yavih`) until they are rewritten one by one. A README with an `## In
yavih` section is checked by the earlier rules ("## In yavih" names `protocol_version`, the headline metric and
`make_manifest`) and reported `W_README_LEGACY`; once every folder is migrated the legacy rules go and the warning
becomes an error.

### Header image

`assets/header.png` is a 1600 x 500 (CSS px) banner at device scale 2, rendered by `python -m yavih.headers <name>`
(`--all` for every packaged folder) from the `header:` block and chips derived from the yaml: the stream kinds, the
readout (multi-label when the labels are), the clip and class counts, the folds, the readings of the bridge template
or the train/eval sizes, and the headline metric. A folder whose task the derived chips do not describe (its own scorer,
its own readings) lists its chips in `header.chips` (1 to 6 strings of at most 40 characters, the first styled as the
media chip, the second as the task chip); they replace the derived ones. The template is `assets/benchmark-header/` in the source
repository, drawn with the [design system](design-system.md) (`assets/design/`); rendering needs a headless Chrome or Chromium (`--chrome PATH` or `$CHROME`). The image lives in the
folder: `benchmarks/<name>/assets/header.png`, committed with the folder and fetched with it, never in the wheel. In a
source checkout `bench lint` warns `W_HEADER_MISSING` when a folder has none.

Every render also writes `assets/header.src.sha256`: the sha256 of the filled HTML the image was rendered from. The
image and the sha file are committed together. `bench lint` warns `W_HEADER_STALE` when an image exists and its sha
file is missing or differs from the current HTML (an edited `header:` block, a chip that changed with the yaml or the
bridge template's readings, an edited template or design). Pixels differ between machines, the HTML does not, so the HTML is what
is compared. `--html-only` writes `assets/header.html` (not committed) and the sha file without rendering. On a pull
request that touches a folder, the `render` workflow renders every header and a contact sheet into its `render`
artifact; it never fails on a stale or missing image. `python -m yavih.headers --all --check` prints `ok`, `missing` or
`stale` per folder. A contributor renders and commits the folder's image and sha
file when a Chrome is at hand; without one, the image comes from that artifact and the sha file from `--html-only`
(or the maintainer adds both before the merge).

### Figures

`assets/preview.yaml` declares the README's figures: per figure an `id`, a `kind` (a core kind or one of the
folder's `preview.py`), a `split`, the `rows` it draws (clip_ids, in display order) and the kind's `options`.
`python -m yavih.previews <name>` renders them where the data is staged (`--suggest --write` drafts the spec):
`assets/preview.png` (id `preview`, the main figure), `assets/preview-<id>.png`, and for a motion figure
`assets/<id>.gif` (shown inline) and `assets/<id>.mp4` (linked), with `assets/preview.src.json` as provenance. The
kinds, sizes, budgets and the pixels-and-licences rule are in the [design system](design-system.md). `bench lint`
warns about missing, stale, undeclared or oversized figure files and fails only on an invalid spec.

## setup.md contract

The agent's first read, and only about setting the benchmark up. H1 `# <name> — setup` (em dash), then exactly these
`##` sections, in this order:

| heading | content |
|---|---|
| `## Obtain the data` | Concrete commands with sizes and expected sha256 per file; disk budget; what is not downloadable and where to request it. Numbered `prepare/` steps run as `yavih bench prepare <name> <step>`. Contains `source.revision` verbatim when set. |
| `## Dependencies` | Every `external[].pip` line verbatim, with the assert-import it must satisfy (`yavih doctor --bench <name>`); prepare-time tools with versions; the word "None" when `external` is empty. |
| `## Input contract` | Per stream: what is handed over, the guaranteed info keys, the facts, any materialization; what the bridge decides itself and the media's pitfalls. Ends with a fenced `yaml` block equal to `input_contract`. |
| `## Output contract` | `[N, D]` fixed; pos requirements in media coordinates and the eligibility numbers; the target coordinate system; what validate checks. Ends with a fenced `yaml` block equal to `output_contract`. |
| `## Prepare & verify` | The prepare and verify commands and what success looks like (the expected `yavih bench verify <name>` result). |
| `## Gotchas` | Only what affects the setup or writing the bridge: mistakes that pass validation on this benchmark. |

**Steps that need a person.** A setup cannot always be finished by an agent alone
([design](design.md#setup-is-finished-with-the-user)). Where a step is a person's (accepting a licence, downloading
from a portal, requesting a key, providing an API credential, choosing the judge models of a judged metric),
setup.md says so in the section it belongs to, in a line that starts with `**Needs you:**` and gives who acts,
where (the URL), what exactly (the files, the form, the choice and its default) and where the result goes (the
directory, the configuration key). The agent that follows setup.md asks the user for exactly that and continues
with the answer; it does not look for another source or pick a default the user was to choose. A benchmark never
fixes a judge model: it fixes the judging prompt and how verdicts become a score, and setup.md asks the user for
the judges, several by default.

The yaml copies may keep the top-level key (`input_contract: ...`) or not; they are compared parsed. Neither
README.md nor setup.md has a `Changelog`, `History`, `Checklist` or `Maintainers` heading. Shipped documents
(setup.md, README.md, `bridge_template.py`) cite nothing a pip-installed user cannot open: no repository
documentation section, `notes/` path or source-tree path; a `https://github.com/Bizilizi/yavih` URL is the
exception. Commands use `yavih bench prepare` / `yavih bench show`; `FOLDER=$(yavih bench path <name>)` remains for
maintainer commands.

## The benchmarks index

`benchmarks/README.md` lists the packaged folders, grouped by capability. Its tables sit between
`<!-- yavih:bench-table index begin ... -->` and `<!-- yavih:bench-table index end -->` markers and are generated
from each folder's `benchmark.yaml` by `python -m yavih.doctables --write`. The same command regenerates every other
list of the packaged benchmarks, each between `<!-- yavih:bench-table <kind> begin ... -->` / `end` markers: the repo
README's table (`readme`) and controls bullet (`controls`), the index's `setup.md` links (`setup_links`), the
[packaged benchmarks](#packaged-benchmarks) table below (`folder`), and in the skill `references/data.md`'s
obtainability table (`data`) and `prepare_only` roots (`prepare_roots`) and `references/readouts.md`'s benchmarks per
readout (`readout_groups`). `--check` exits 1 when a block is stale; `--print <kind>` prints one block:

```
### audio (2)

| Benchmark | Description | Readout | Media | Source |
|---|---|---|---|---|
| [esc50](esc50/README.md) | ESC-50 environmental sound classification (...) | clf | audio | public (obtain: auto) |
```

One `### <capability> (<n>)` table per capability that has a benchmark, in `yavih.suites.CAPABILITIES` order; a
benchmark with several capabilities is listed under each (a folder without `capability`, which `bench lint`
refuses, would land under `untagged`). Within a table one row per folder, sorted by name; the first cell links
`<name>/README.md`; the description names every alias in backticks; `Readout` is the folder's `readout`; `Media`
names what is handed over; `Source` is `source.kind` in words (public, torrent, manual portal, private mirror,
derived). Below the tables: the folder layout in one paragraph and a link to each folder's `setup.md`.

The `capabilities` kind is the short overview for the repo README: one row per capability with the number of
benchmarks and the first four names (sorted, each linked to its folder README by GitHub URL, `+ N more` after
them), then a link "All N benchmarks → the index" to `benchmarks/README.md`.

### Capability

`capability` tags what a benchmark measures, from the one vocabulary suites group by (`yavih.suites.CAPABILITIES`:
`audio`, `visual`, `audio-visual`, `temporal`, `spatial`, `retrieval`, `generation`). A benchmark may carry several, e.g.
`[audio-visual, temporal]` for a synchronisation task; tag every capability a suite might list it under.
`yavih bench list` and `yavih bench info` show the tags, the index and the `capabilities` table group by them.
They are not hashed: retagging a folder changes no hash and needs no changelog entry.

## Tests that pin the documentation

- `tests/test_packaged_folders.py` runs every `bench lint` check on every packaged folder (one test per folder and
  check, so a new folder is covered without editing the test), and checks that aliases are unique and resolve with
  the same `protocol_hash`, that the index lists every packaged folder under each of its capabilities with correct
  rows and links that resolve, that the generated tables are current, that every folder's capability tags agree with
  the shipped suites, and that the lint catches what it claims on a mutated copy of `esc50`.
- Each folder's `tests/test_folder.py` pins what nothing else checks: the sha256s match and the gzip header is
  reproducible, splits are assigned once, classes are contiguous, the curation sums hold, targets and metrics on
  hand-checked inputs, the bridge template, a reader smoke on synthetic media (helpers in `yavih.testing.folder`). It
  never runs `bench lint` (the test above does, once per folder, on a conformance verdict cached under the core's
  sources and the folder's content) and never pins README.md / setup.md wording: the lint checks their structure.
- `tests/test_extensibility.py` checks that a `yavih bench new` scaffold of every readout loads and passes the lint
  with only the warnings of what its author still has to fill in (`W_TODO`, the header and figure warnings,
  `W_SMOKE_MISSING`; plus `W_CONFORMANCE_SKIPPED` where the copied protocol's external package is absent),
  that its generated `tests/test_folder.py` passes (the tests that need the benchmark's
  own data skip with a `TODO:` reason), and covers out-of-tree folders (`$YAVIH_BENCH_PATH`, entry-point packs).

## yavih bench lint

`yavih bench lint <name|path>... [--all] [--skip CHECK] [--json]` runs the folder contract (`yavih.lint`) on packaged
or out-of-tree folders. Errors exit 2 (a contract violation); warnings do not fail. Each check has an id
(`yavih.lint.CHECKS`, in run order) and can be skipped; a check that crashes is itself an error (`E_LINT_CRASH`).

| check | codes | what it checks |
|---|---|---|
| `yaml` | `E_YAML`, `E_SCHEMA`, `E_NAME`, `E_LAYOUT` | `benchmark.yaml` exists and parses; `Benchmark.load` succeeds; `name` equals the folder name. |
| `hashes` | `E_CHANGELOG_HASH` | The newest changelog entry records the computed `protocol_hash` and `input_hash` and does not supersede its own digests. |
| `conformance` | `E_CONFORMANCE_MISSING`, `E_CONFORMANCE_STALE`, `E_CONFORMANCE_DRIFT`, `E_CONFORMANCE_SCHEMA`, `W_CONFORMANCE_SKIPPED` (warning) | `conformance/expected.json` exists, was recorded at the folder's `protocol_version`, and the scoring path reproduces it within tolerance ([conformance](conformance.md)); skipped with a warning when a pinned external package is absent here. |
| `hashed` | `E_HASHED_PROSE` | No prose (a string of 8+ words or 80+ characters) inside a hashed view: it would fork the hash on a wording edit; prose belongs in `manifest.upstream`, README.md or setup.md. |
| `layout` | `E_LAYOUT` | `README.md`, `setup.md`, `benchmark.yaml`, `manifest.csv.gz`, `bridge_template.py`, `make_manifest.py`, `tests/test_folder.py` exist; `prepare/` is non-empty; `classes.csv` exists iff `manifest.classes`; no `__init__.py` in the folder or `tests/`. |
| `manifest_script` | `E_MAKE_MANIFEST`, `W_MAKE_MANIFEST_DOC` (warning) | `make_manifest.py` has a module docstring, the re-freeze recipe ([make_manifest.py](#make_manifestpy)), read with `ast` only; the docstring names `--check`. |
| `reader` | `E_READER` | An optional `reader.py` loads and its `iter_samples` accepts `shard=`. |
| `budget` | `E_MANIFEST`, `E_BUDGET`, `E_CURATION` | The manifest reads; `budget.clips` equals the frozen rows per read split; `manifest.upstream.curation` exists, its `per_split.*.listed` equal the frozen rows, and listed plus excluded equals `total_upstream`. |
| `header` | `E_HEADER`, `W_HEADER_MISSING`, `W_HEADER_STALE` (warnings) | `benchmark.yaml` has a `header: {name, title, venue, abstract}` block (its content is checked by the loader: non-empty strings, an abstract of at most 60 words). Where the header template is at hand (a source checkout; skipped for an installed wheel): `assets/header.png` exists (`W_HEADER_MISSING`), and `assets/header.src.sha256` equals the sha256 of the current header HTML; otherwise the image predates its yaml, chips or template, or it has transparent pixels, an incomplete render (`W_HEADER_STALE`). |
| `preview` | `E_PREVIEW_SPEC`, `W_PREVIEW_MISSING`, `W_PREVIEW_STALE`, `W_ASSET_SIZE` (warnings) | Where the design system is at hand (a source checkout): `assets/preview.yaml` parses and names known kinds, splits, clip_ids and options with the row count its kind draws (`E_PREVIEW_SPEC`); it exists and every declared figure file exists (`W_PREVIEW_MISSING`); `assets/preview.src.json` records the current source of each figure, no still has transparent pixels (an incomplete render), and no undeclared `preview*.png` / `clip*.png` / `*.gif` / `*.mp4` file is left (`W_PREVIEW_STALE`); no file over its size budget and `assets/` at most 10 MB (`W_ASSET_SIZE`). |
| `readme` | `E_README`, `E_README_GLANCE`, `E_README_HASH`, `W_README_ASSET` (warning), `W_README_LEGACY` (warning) | The [README.md contract](#readmemd-contract): header image, links line, no H1, the sections in order, a bibtex block; exactly one "at a glance" block before the first `##`, equal to `python -m yavih.doctables --glance <name>` (`E_README_GLANCE`); a `](assets/<file>)` link other than the header image (outside an HTML comment) names an existing file (`W_README_ASSET`). A README with `## In yavih` is the legacy shape: the earlier rules and `W_README_LEGACY`. |
| `setup` | `E_SETUP` | The [setup.md contract](#setupmd-contract). |
| `external` | `E_EXTERNAL`, `W_EXTERNAL_NOT_RELEASED` (warning) | Every `external[].pip` starts with `pip install `; one that installs from a repository, a URL or a path (not a released PyPI wheel) is warned: copy that code into the folder instead. |
| `codecs` | `E_CODEC_SELFTEST` | Every folder or entry-point codec the output schema names passes `yavih.codecs.self_test` ([codecs](codecs.md#writing-a-codec)). |
| `obtain` | `E_OBTAIN` | `obtain` is exactly `{tier, how}`, a known tier and a non-empty `how`. |
| `core` | `E_CORE` | `core` names the yavih core releases that can load the folder (a PEP 440 specifier; its syntax is the loader's, `E_SCHEMA`). Loading a folder under a release outside it is refused with `E_CORE_VERSION` (exit 3, the pip line in the message); a development build is never refused. |
| `capability` | `E_CAPABILITY`, `W_CAPABILITY_UNKNOWN` (warning), `W_SUITE_CAPABILITY` (warning) | `capability` is a non-empty list of capability tags (`[a-z][a-z0-9-]*`); a tag outside `yavih.suites.CAPABILITIES` is the folder's own (`W_CAPABILITY_UNKNOWN`). A shipped suite that lists the benchmark (by name or alias) in a group whose capability is not among its tags is a warning (`W_SUITE_CAPABILITY`). |
| `template` | `E_TEMPLATE`, `W_READING_UNKNOWN` (warning) | `bridge_template.py` has a literal `describe()["model"]` and a `reading`; a reading outside `a`/`v`/`av`/`t` (`t`: the model is given text) that the folder's `eval.py` `READINGS` does not declare is a warning. |
| `citations` | `E_NOTES_LINK`, `E_CITATION` | No shipped text file names a `notes/` path; setup.md, README.md and `bridge_template.py` cite nothing a pip-installed user cannot open. |
| `imports` | `E_IMPORT` | `reader.py` / `eval.py` / `preview.py` import in a fresh interpreter with torch and the `external` packages blocked. |
| `smoke` | `W_SMOKE_MISSING`, `W_SMOKE_LARGE`, `W_SMOKE_ONE_CLASS` (warnings) | The manifest marks the rows of its smoke run (the `smoke` column, [smoke rows](#smoke-rows)): present, at most 256 per split, and of two classes at least in a split a readout is trained on. |
| `todo` | `W_TODO` (warning) | Unfilled `TODO` markers in `benchmark.yaml`, README.md, setup.md, `reader.py`, `eval.py`, `make_manifest.py`, `classes.csv`, and `TODO:` markers in `tests/*.py` and `prepare/*` (a folder test may name the bridge template's own `TODO` slots without the colon). |

A path without `benchmark.yaml` yields `E_LAYOUT`; an unknown name or check is a usage error (exit 1).

## Packaged benchmarks

The full index with descriptions, media and sources is [benchmarks/README.md](../benchmarks/README.md);
`yavih bench list` shows the same set with sizes and site status.

<!-- yavih:bench-table folder begin (generated from each folder's benchmark.yaml: python -m yavih.doctables --write) -->
| benchmark | scorer | label kind | streams | headline | eval.py |
|---|---|---|---|---|---|
| audiocaps_t2a | audiocaps_t2a | none | caption (cell) | `fd_passt` | yes, `external` |
| audioset20k | clf | multi | video, audio | `map` |  |
| av_syncbench | av_syncbench | none | video, audio, edited_audio | `acc_task_mean` | yes |
| ave | seq | segments | video, audio | `seg_acc` |  |
| ave_causal | stream | none | video, audio | `sec_acc_gru` | yes |
| avrobustbench (alias `vggsound_2c`) | clf | single | video, audio (materialized) | `macc` | yes |
| avsync | clf | single | video, audio (materialized) | `acc` | yes |
| beijing_opera | beijing_opera (5 folds) | single | audio | `top1_acc_mean` | yes |
| charades | clf | multi | video | `map` |  |
| crema_d | clf (5 folds) | single | audio | `top1_acc_mean` | yes |
| dcase2016_sed | dcase2016_sed | multi | audio | `event_onset_200ms_fms` | yes |
| diving48 | clf | single | video | `acc` |  |
| epic100_anticipation_stream | stream | none | video, audio | `mt5r_action_gru` | yes |
| epic_sounds_det (alias `epic_sounds_detection`) | epic_sounds_det | multi | audio | `map_avg` | yes |
| esc50 | clf (5 folds) | single | audio | `acc_mean` |  |
| fma_small_genre | clf | single | audio | `acc` |  |
| fsd18_kaggle | clf | single | audio | `map_at_3` | yes |
| fsd50k | clf | multi | audio | `map` |  |
| gunshot_triangulation | gunshot_triangulation (7 folds) | single | audio | `top1_acc_mean` | yes |
| in1k (aliases `imagenet1k`, `imagenet`) | clf | single | image | `acc` |  |
| intphys2019 | intphys2019 | none | video (materialized) | `rel_acc` | yes |
| k400 | clf | single | video | `acc` |  |
| libricount | clf (5 folds) | single | audio | `top1_acc_mean` | yes |
| llp_avvp | llp_avvp | multi | video, audio | `seg_type_av` | yes |
| mimetics | clf | single | video | `acc` | yes |
| minds14_intent | minds14_intent (60 folds) | single | audio | `acc_lang_mean` | yes |
| nsynth | clf | single | audio | `pitch_acc` | yes |
| nyuv2_depth | grid | none (targets) | image | `d1` | yes |
| perception_test_action_loc | perception_test_action_loc | multi | video, audio | `tmap` | yes |
| perception_test_sound_loc | perception_test_sound_loc | multi | video, audio | `tmap` | yes |
| ravdess_emotion | clf (5 folds) | single | video, audio | `acc_mean` |  |
| speech_commands | clf | single | audio | `top1_acc` | yes |
| ssv2 | clf | single | video | `acc` |  |
| thumos14_oad | stream | none | video, audio | `frame_map_gru` | yes |
| ucf101 | ucf101 (4 folds) | single | video | `acc_mean` | yes |
| unav100 | unav100 | multi | video, audio | `map_avg` | yes |
| unav100_causal | stream | none | video, audio | `map_gru` | yes |
| urbansound8k | clf (10 folds) | single | audio | `acc_mean` |  |
| vggsound_retrieval | vggsound_retrieval | none | video, audio | `r@1` | yes |
| vggsounder | clf | multi_sets | video, audio | `auc_pr` | yes, `external` |
| vggsounder_retrieval | vggsounder_retrieval | none | video, audio | `r@1` | yes |
| vggsounder_v2a | vggsounder_v2a | none | video (materialized) | `fd_passt` | yes, `external` |
| vggss_box | box | box | video, audio | `iou_mean` |  |
| vggss_loc | vggss_loc | none | video, audio | `ciou@0.5` | yes |
| vocal_imitations | clf (3 folds) | single | audio | `map_mean` | yes |
| voxlingua107 | clf (5 folds) | single | audio | `top1_acc_mean` | yes |
<!-- yavih:bench-table folder end -->
