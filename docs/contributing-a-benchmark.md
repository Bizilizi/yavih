# Contributing a benchmark

The steps below take a benchmark from nothing to a pull request against yavih. Follow them in order: each step
names the commands to run and ends with a **Done when:** line, and the next step assumes it holds. The contract a
folder must satisfy is the [benchmark folder](benchmark-folder.md) reference; this page links to it instead of
repeating it, and spells out only what the code checks without a reference page saying so. The reasons behind
the rules are in [design](design.md).

**The core is read-only for a benchmark contribution.** Whatever your protocol needs that yavih does not ship (a
scorer, a head or loss, a metric, an output type, a bridge-check gate, an eligibility rule, a synthetic stand-in, a
reading, a capability tag, a label kind) goes into the folder through the extension points of
[extending through a folder](extending-through-a-folder.md): that is the intended path, not a workaround. A pull
request that adds a benchmark changes files inside its folder only.

Throughout, `<name>` is the new benchmark's name (`[a-z][a-z0-9_]*`, the folder name, the `name:` in
`benchmark.yaml`) and `F=benchmarks/<name>` is its folder.

**What a contribution touches: `benchmarks/<name>/` only.** The repository's `benchmarks/` directory is where the
folders live (the wheel ships the core only; users fetch a folder from the catalog, [catalog](catalog.md)). The
folder's header image and README figures are part of the folder (`assets/`, step 11). The generated benchmark tables and
`catalog/index.json` are written by CI after the merge: never regenerate or commit them in a benchmark pull request.

## The benchmark defines the benchmark

yavih is a repository of benchmark implementations. It does not dictate what a benchmark looks like or how it
measures: the benchmark folder defines that. For every choice that can move a number (a metric, a decoding setting,
a count, a threshold, a split, an aggregation), the folder follows, in this order:

1. **the official guidelines**: the benchmark authors' code, configs, paper and challenge rules;
2. **a widely recognised third-party implementation**, where the official source is silent;
3. **common sense applied to the specifics of the benchmark** and what it wants to measure, where both are silent.

A value that is right for one benchmark is not a default for another. A setting another folder uses, a default of
the core or a convention of similar benchmarks never outranks the benchmark's own source: check every setting you
inherit (from `bench new --like`, from a core scorer) against that source. `epic_sounds_det` is the example: a
decoder shared by four detection folders kept 100 segments per recording, which made a quarter of the EPIC-SOUNDS
validation events impossible to recall, where the official baseline keeps 2 000.

**yavih tooling helps; it does not decide.** Benchmarks are unified only by using the same yavih tooling (scorers,
metrics, readers, checks), and the tooling exists to reuse common code and keep folders small. It does not fix how a
benchmark measures: every setting that can move a number stays the folder's to set. A folder is free not to use the
tooling at all; using it is recommended wherever it fits the benchmark's source. Never bend a protocol to fit a
tool: where the tooling cannot express what the source does, the folder carries its own code
([extending through a folder](extending-through-a-folder.md)), and the pull request says what the tooling lacks.

Where the code that computes the number comes from, and how it is copied and credited, is
[Grounding the evaluation](#grounding-the-evaluation) below; read it before step 2.

## 0. Fork, clone, install

```bash
gh repo fork Bizilizi/yavih --clone && cd yavih     # or fork on GitHub, then git clone your fork
git switch -c bench/<name>
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu     # or your CUDA build
pip install "setuptools>=77" "setuptools-scm>=10" wheel
pip install -e ".[media,dev]"
```

The version comes from git tags, so clone with history (no `--depth`). The `dev` extra brings pytest, ruff and the
`media` and `probe` extras ([development](development.md#setting-up)).

**Done when:** `yavih --version` prints a version and `yavih bench lint --all` exits 0 on the untouched checkout.

## 1. Scaffold

**Pick a free name.** `yavih bench list` shows the folders that exist, and the open pull requests show the ones on
their way; a name is `[a-z][a-z0-9_]*` and says the dataset and, where a dataset has several tasks, the task
(`epic_sounds_det`).

```bash
yavih bench new <name> --scorer clf --dir benchmarks                # copies the scorer's default folder
yavih bench new <name> --like vggsounder --dir benchmarks            # or the folder closest to yours
```

`--like` picks the folder whose machinery is copied; without it the readout's default is used (`clf` esc50, `seq`
ave, `grid` nyuv2_depth, `box` vggss_box; any other scorer: the first folder that uses it). `--like` a folder that owns
its scorer copies it under the new folder's name (its `eval.py` `SCORER`, its metrics' `readouts`, the yaml's `scorer`). Pick the folder whose streams and readings are closest to the new
benchmark: `vggsounder` or `audioset20k` for an audio-visual one whose bridge serves `a`, `v` and `av`, `k400`
for video only.

What the scaffold holds, and what has to be replaced:

| file | where it comes from | replace with |
|---|---|---|
| `manifest.csv.gz`, `classes.csv` | copied from `--like` (a loadable folder needs them) | your frozen manifest (step 3) |
| `bridge_template.py` | copied from `--like` | your benchmark's template (step 6) |
| `reader.py`, `eval.py` | copied from `--like` when it has them, with a `# TODO: copied verbatim from <like> by yavih bench new` banner as the first lines | your own, or delete them (steps 3 and 7) |
| `benchmark.yaml` | `--like`'s yaml renamed: `protocol_version: 1`, one `changelog` entry with the hashes the scaffold computes, `aliases: []`, a `header:` block and `obtain.how` with `TODO`, `--like`'s `capability` under a `TODO` comment | your protocol (step 2) |
| `README.md`, `setup.md` | written from the folder contract, `TODO` in every section | your docs (step 5) |
| `make_manifest.py`, `prepare/01_obtain.sh` | stubs that exit 2 | your freeze and prepare steps (steps 3 and 4) |
| `tests/test_folder.py` | generated: the shared checks of `yavih.testing.folder`, `--like`'s values pinned, two tests that skip with a `TODO:` reason | your folder tests (step 9) |
| `conformance/expected.json` | recorded for the copied protocol (`conformance: recorded`); when the package that protocol needs is not installed here (the authors' `vggsounder` package for `--like vggsounder`), `--like`'s fixture copied with the new folder's identity and `recorded_with.copied_from` (`conformance: copied from <like>`) | your fixture (step 8) |

Never copied: `--like`'s `curation.json`, `notes/`, `tests/`, `prepare/` and `assets/`. Until step 3, every number
in the folder is `--like`'s. The command's last lines say how the fixture was made; a copied one is correct for the
copied scoring path (its manifest, classes, `eval.py` and metrics are `--like`'s unchanged) and is re-recorded here
once the package is installed (step 8).

**Done when:** `yavih bench lint <name>` exits 0 with only `W_TODO` warnings (plus `W_CONFORMANCE_SKIPPED` while the
copied protocol's package is absent), and
`python -m pytest $F -q -p no:cacheprovider -o addopts="--import-mode=importlib"` passes (two tests skip).

## 2. Write the protocol in `benchmark.yaml`

Every key is described in the [schema](benchmark-folder.md#benchmarkyaml). Decide, in this order:

1. **Source and obtainability.** `source` (kind, URLs, a pinned `revision`, licence) and `obtain: {tier, how}`:
   `tier` is `auto` (fetchable unattended), `manual-download` (a person downloads it from an official portal),
   `needs-licence` (a human signs a licence), `needs-data-owner` (only its holder has it) or `site-only`; `how` says
   in one or two sentences who acts and how. Only public upstream files enter the protocol: the manifest is frozen
   from the official annotation files anyone can download (step 3), each pinned by sha256.
   **Data comes from the official source**: the dataset's own portal and its official way of getting the data, and
   the tier is the official source's. A mirror is never a source, not even an open one of gated data: mirrors are
   published and adopted by yavih's maintainers, one by one. Media that has to be fetched clip by clip from a public
   platform (YouTube and the like) goes missing over time: say so in the pull request and give the number of clips,
   so that a maintainer can decide whether a mirror can be made.
2. **Data roots.** `data.roots.<root>` with a `default` (`"${data.root}/<name>"`) and a `description` of the
   staged layout; scripts and tests resolve roots through it ([configuration](configuration.md)).
3. **Streams and the input contract.** Which stored file each stream reads (`streams`), what is handed over
   (`input_contract.handed_over`, one sentence per stream), the media facts guaranteed (`input_contract.info`) and
   the label facts (`input_contract.facts`). Hand over the stored file; transform it only when the label
   requires it.
4. **Labels, splits and the readout.** `manifest.label`, `splits` roles (`train`, `eval`, `floor`, `folds`,
   `unused`), `readout`, `readout_params`, `targets` (grid only). Say what a trained probe selects its epoch on
   ([selection rows](readouts.md#selection-rows)): a validation split the dataset ships is `splits.validation`; where
   several rows are cut from one recording, video or artist and the source prescribes nothing, name that manifest
   column in `protocol.holdout_groups`, so that the selection rows are not near-copies of the training rows.
5. **The output contract.** `requires` (position axes, stream tags, grid coverage or scored seconds) and
   `target_frame`.
6. **Metrics.** Headline, list, floors, controls, chance, intervals. Every name resolves in the metric registry or
   the folder's `eval.py` `METRICS`; every `protocol` key is consumed by a metric, the readout, `eval.py`
   (`PROTOCOL_KEYS`) or `input_contract.facts`.
7. **Authors' code.** Copy it into the folder: the authors' scorer, or where they have none a well-recognised
   implementation, as much as the benchmark needs, each copied file starting with a comment naming the repository,
   commit, upstream path and changes ([Grounding the evaluation](#grounding-the-evaluation)). Only when the authors' code is a
   released wheel on PyPI is it imported instead: listed under `external` (import name, `pip install <name>==<version>`,
   version pin, what it is used for) and called from `eval.py` (step 7). An install from a git URL is never used
   (`W_EXTERNAL_NOT_RELEASED`): agents refuse it, and copied code can be read and audited. Neither is ever added to
   `pyproject.toml`.
8. **The header.** `header: {name, title, venue, abstract}`: the display name, the paper title,
   `"<authors> · <venue> <year>"` and a neutral abstract of at most 60 words. The README header image is rendered
   from it (step 11).
9. **Core.** `core: ">=X.Y,<Z"`, the PEP 440 specifier of the yavih core releases that can load and score the folder
   (`bench lint` requires it; not hashed). Use the current one of the other folders unless the folder needs a newer
   core; the catalog picks a revision of the folder by it ([catalog](catalog.md#choosing-a-revision)).
10. **Capability.** `capability: [...]`: what the benchmark measures, one or more of `audio`, `visual`,
   `audio-visual`, `temporal`, `spatial`, `retrieval`, `generation` (`yavih.suites.CAPABILITIES`, the vocabulary suites group
   by). The benchmarks index and `yavih bench list` group by it; tag every capability a suite might list the
   benchmark under (a synchronisation task is `[audio-visual, temporal]`). The scaffold keeps the `--like`
   folder's tags under a `TODO` comment. Not hashed.
11. **Budgets.** `budget.clips` equals the frozen rows per split (checked); `media_gb` is measured on the staged
   media; `extract_min_per_1k_clips_ref` and `probe_minutes_ref` (one entry for the readout) are measured, never
   guessed. Write them from your own bridge check (`clips_per_s`) and probe wall time with a real model on the full
   data; the trial run (step 13) only checks that a toy model's extraction does not already exceed the first.

**Done when:** `yavih bench info <name>` loads the folder, and `yavih bench lint <name>` reports no `E_SCHEMA`,
`E_OBTAIN`, `E_HEADER`, `E_CAPABILITY` or `E_EXTERNAL`.

## 3. Freeze the manifest: `make_manifest.py`

`make_manifest.py` re-derives `manifest.csv.gz` and `classes.csv` from the public upstream files, byte for byte.
Follow the conventions of `benchmarks/esc50/make_manifest.py`:

- **Docstring.** The re-freeze recipe: names every input (upstream file, commit, sha256), the outputs, the curation
  applied, and a `Usage::` block with the commands below, `--check` among them. It is what
  `yavih bench show <name> make_manifest` prints and what `--help` shows (`argparse.ArgumentParser(description=__doc__)`),
  so README.md does not repeat it (`bench lint`: `E_MAKE_MANIFEST` without a docstring, `W_MAKE_MANIFEST_DOC` without
  `--check`).
- **Pinned inputs.** The upstream sha256s and commit are module constants; a file with another sha256 is refused
  (`SystemExit` naming both digests).
- **Roots.** `--media-root` defaults to `config.folder_root(HERE, "media_root", args.media_root)`
  (`from yavih import config`; `HERE = Path(__file__).resolve().parent`): the folder's declared root resolved
  through the configuration layers without loading the manifest being rewritten. Catch `config.ConfigError` and
  exit with "pass --media-root or configure …".
- **`--no-media --metadata FILE`** re-freezes from the public metadata alone (no presence or header checks); this
  is what the folder test runs where no media is staged.
- **`--check`** re-derives and compares with the committed `manifest.csv.gz` (decompressed) and `classes.csv`,
  writes nothing, and exits 1 when either differs. `--out DIR` (default `HERE`) writes elsewhere.
- **Bytes.** Rows in a fixed column and row order through `yavih.freeze`: `csv_bytes`, `gzip_bytes` (no file name,
  `mtime=0`), `write_if_changed`; a train cap is a seeded draw with `class_balanced_subsample(labels, max_clips,
  seed)`.
- **Smoke rows.** The last column, `smoke`, marks the rows of the benchmark's smoke run (`yavih plan smoke`): a few
  rows of every split that is read, of two classes at least where a readout is trained, and one for each case the
  scorer treats differently ([benchmark folder](benchmark-folder.md#smoke-rows)). `yavih.freeze.smoke_marks(splits,
  groups)` writes it from the rows' groups. It is not declared in `benchmark.yaml` and is outside every hash.
- **Output.** The `manifest.upstream` block (`source`, `sha256`, `rows`, `upstream_files`, `curation`) and the
  manifest digests are printed as JSON on stdout; paste them into `benchmark.yaml` (`manifest.sha256` and
  `manifest.classes_sha256` are over the decompressed bytes).

Rules that keep a freeze honest: cap the train population in the manifest (a frozen draw), never at probe time,
and never cap eval; record every exclusion under `curation.excluded` with its reason, so that `listed + excluded ==
total_upstream`; freeze only from files anyone can download again.

```bash
python $F/make_manifest.py --media-root /path/to/staged/<name>       # write the manifest, print the upstream block
python $F/make_manifest.py --check                                    # re-derive and compare, write nothing
python $F/make_manifest.py --no-media --metadata /path/to/annotations.csv --check
```

**Done when:** `--check` exits 0, a second run without it reports both files unchanged, and `yavih bench lint
<name>` reports no `E_BUDGET` or `E_CURATION`.

## 4. Prepare steps

Replace `prepare/01_obtain.sh` with the numbered steps the data needs ([prepare/ steps](benchmark-folder.md#prepare-steps)):
download with expected sha256s, verify, build indexes, materialize only what a label requires, re-freeze. A step
resolves its roots with `ROOT="${ROOT:-$(yavih config get <name>.media_root)}"`, never a site path, and runs as
`yavih bench prepare <name> <step>` with `FOLDER` and `YAVIH_BENCH` set.

```bash
yavih bench prepare <name>                 # lists the steps
yavih bench prepare <name> 01              # runs one
yavih bench verify <name> --census         # manifest hash, presence per split, a read sample, the media-info table
```

**Done when:** every step runs on a clean staging directory, and `yavih bench verify <name> --census` reports eval
coverage at or above `splits.min_eval_coverage`, `labels_ok`, a successful read sample and the media-info table
written.

## 5. `setup.md` and `README.md`

Write both against their contracts: [setup.md](benchmark-folder.md#setupmd-contract) (for the agent that sets the
benchmark up: the six sections in order, ending the contract sections with a copy of the yaml blocks) and
[README.md](benchmark-folder.md#readmemd-contract), the benchmark's page for people: header image, links line, the
"at a glance" block, `## The task`, `## The data`, `## How it is scored`, the optional `## Reference numbers`, and
`## Citation`. [Writing a README](writing-a-readme.md) says what each section answers, with a worked example. Write
the glance block with `python -m yavih.doctables --glance <name> --write` (and again after a yaml edit: `bench lint`
reports a stale one as `E_README_GLANCE`); never by hand. Nothing an agent needs goes into README.md: how to read
the numbers (floor values, noise, the smallest gap that means something) goes into `metrics.notes` in
`benchmark.yaml`, the re-freeze recipe into the `make_manifest.py` docstring (step 3), transcription and dependency
facts into setup.md. A step only a person can take (a licence, a portal, a key, an API credential, the judge
models of a judged metric) is written in setup.md as a `**Needs you:**` line saying who does what, where, and where
the result goes: the agent that sets the benchmark up asks the user for it
([setup.md contract](benchmark-folder.md#setupmd-contract)). Both are shipped in the wheel: link only what a pip install can open (a public dataset page, a
`https://github.com/Bizilizi/yavih/blob/main/docs/<page>.md` URL, a `yavih …` command). Local maintainer notes may
live in the folder's `notes/`, which git ignores: it is never committed, shipped or linked.

**Done when:** `yavih bench lint <name>` reports no `E_README`, `E_README_GLANCE`, `E_SETUP`, `E_CITATION` or
`E_NOTES_LINK`, and no `W_README_LEGACY`.

## 6. `bridge_template.py`

The template is what `yavih bridge new <name> --model M` copies for users, and what an agent fills with its model's
code. It carries the benchmark's streams, the `input` rules to declare, `used` reporting and positions in media
coordinates ([bridge](bridge.md)). These parts are read by code, so write them exactly as shown:

- **The model literal.** `describe()` holds the line `"model": "TODO-model",` on its own line, indented, with one
  space after the colon and a trailing comma (`bench lint` check `template` matches
  `^\s+"model": "[A-Za-z0-9_.-]{1,64}",`). The optional file label is a class attribute `name = "TODO-model-<name>"`.
  `yavih bridge new … --model M` replaces `"TODO-model"` in both with `M` and reports what it filled (`filled`:
  `describe()['model']`, `Bridge.name`).
- **The reading.** Either a literal `"reading": "v",` in `describe()`, or, for a template that serves several
  readings, an `ARGS` entry `"reading": ArgSpec(type=str, default="av", choices=("a", "v", "av"), help=…),` and
  `"reading": self.reading` in `describe()`. Every value is in `a`, `v`, `av`. `yavih.lint.template_readings` reads
  these values; suites, `plan init` and the header chips use them, and `bridge new --reading R` fills the literal
  or the `ArgSpec` default.
- **The preprocessing source slot.** A docstring line starting with `Preprocessing source` followed by an indented
  block whose first line starts with `TODO` (or an inline `Preprocessing source: TODO <repo>@<commit>
  <file>::<function>`). `bridge check` warns `W_NO_PREPROCESSING_SOURCE` until the user pastes the model's own
  code there ([bridge](bridge.md)).
- **Unfilled values.** `weights_ref`, `norm.source` carry `TODO` and the `norm` constants are `None`, so `bridge
  check` refuses an unfilled copy with `E_TEMPLATE_UNFILLED`.
- **Decode in `prepare()`.** The template decodes in [`prepare()`](bridge.md#prepare) and returns a dict (decoded
  frames or waveform, their times, the `used` entry); `encode()` reads `sample.prepared` and the stream `info`,
  never `bytes()` or `open()` (the bytes are released after `prepare`).

**Done when:** `yavih bench lint <name>` reports no `E_TEMPLATE`; `yavih bridge new <name> --model toy --out
/tmp/b/` writes a copy whose `filled` lists `describe()['model']`; `yavih bridge check /tmp/b/toy_<name>.py --bench
<name> --synthetic` refuses it with `E_TEMPLATE_UNFILLED` and nothing else.

## 7. `eval.py` (only when needed)

Write a `eval.py` only when the registry lacks what the protocol needs: a metric (`METRICS`), protocol keys it
consumes (`PROTOCOL_KEYS`), target construction (`targets`), the authors' scorer (`score`), a cross-reading join
(`join`), a scorer of the folder's own (`SCORER`, any kind, with its own heads and losses), output types (`CODECS`),
bridge-check gates (`BRIDGE_CHECKS`), an eligibility rule (`eligible`) or readings of its own (`READINGS`)
([eval.py hooks](benchmark-folder.md#evalpy-hooks); every point: [extending through a folder](extending-through-a-folder.md)).
A folder scorer that no core fixture covers ships its own stand-in in `testing.py` for step 12.
Module scope imports only the standard library, numpy and yavih core. Copied authors' code lives in a module next to
`eval.py`, loaded at call time (`nyuv2_depth/probe3d_metrics.py`); a released PyPI package is imported at call time
through `yavih.external.require(name, pip, version_pin)` with the matching `external` entry. A `eval.py` copied by
the scaffold is deleted when the folder needs none.

**Done when:** `yavih bench lint <name>` reports no `E_IMPORT`, and `test_metric_names_resolve` passes.

## 8. Record the hashes and the conformance fixture

A new folder has one `changelog` entry, `version: 1`, with `protocol_version: 1`. Its `protocol_hash` and
`input_hash` must be the ones the folder computes; `yavih bench lint <name>` (`E_CHANGELOG_HASH`) prints the exact
lines to write. Until the pull request is merged, keep that one entry and update its two hashes after every edit
that moves them; nothing goes under `supersedes`, since no result was ever filed under the earlier digests. Every
later change to a merged folder follows [hashing: migration](hashing.md#migration).

The hashes cover the declaration, never the code: what pins the folder's scoring behaviour (its `eval.py`, the
metrics and readout it uses) to `protocol_version: 1` is the conformance fixture
([conformance](conformance.md)). Record it once the protocol, `eval.py` and `external` entries are final:

```bash
yavih bench conformance <name> --record
```

writes `conformance/expected.json` (the scoring path's numbers on a generated population; a few KB, no inputs
stored). Re-record after every later edit that moves them, as long as the folder is unmerged: while the changelog
has its one entry, `--record` overwrites the record without comparing, including the fixture the scaffold recorded
for the copied protocol or copied from `--like` (`recorded_with.copied_from`, when the package the copied protocol
needs was absent at scaffold time). Once the folder has a second changelog entry, a moved number means a `protocol_version`
bump (or `--same-version --reason TEXT`), and `--record` refuses to overwrite differing values otherwise.

**Done when:** `yavih bench lint <name>` reports no `E_CHANGELOG_HASH` and no `E_CONFORMANCE_*`, and
`python -m pytest tests/test_hashing.py tests/test_conformance.py -q -p no:cacheprovider -o addopts="--import-mode=importlib"` passes.

## 9. Folder tests

Make `tests/test_folder.py` this folder's: replace the pinned `--like` values (streams, clips per split, readings,
output contract, external packages), add the folder's own facts (columns, classes, curation sums; never the wording of
README.md or setup.md, whose structure `bench lint` checks), and write the two tests the scaffold skips:

- `test_make_manifest_check`: run `make_manifest.main(["--no-media", "--metadata", <file>, "--check"])` on the public
  metadata (or on a copy rebuilt from the committed manifest, as esc50's `test_make_manifest_check_from_metadata`
  does) and assert exit 0 and the printed `upstream` block equal to the yaml's;
- `test_reader_smoke_synthetic_raw`: write synthetic media for a few manifest rows into a temporary root and assert
  what `Benchmark.from_dir(HERE, data={…}).reader(split, rows=…)` hands over: streams, `info` keys, `meta`, canaries.

Tests that need staged media skip when no data root is configured (`yavih.testing.folder.site_root`).

**Done when:** the folder's tests pass with no `TODO:` skip, and `yavih bench lint <name>` reports no `W_TODO`.

## 10. Lint and tests

```bash
yavih bench lint <name>
python -m pytest benchmarks/<name> -q -p no:cacheprovider -o addopts="--import-mode=importlib"
ruff check benchmarks/<name>
```

The folder's tests are its own; CI also runs the repository's checks that read every folder. The benchmark lists in
the repository are generated by CI from the folders: never edit a row between `yavih:bench-table` markers, and do
not run `python -m yavih.doctables --write` in the pull request.

**Done when:** `yavih bench lint <name>` reports nothing, the folder's tests pass and ruff is clean.

## 11. Figures

The header image and the README figures live in the folder's `assets/`, committed with it and drawn with the
[design system](design-system.md) ([header image](benchmark-folder.md#header-image), [figures](benchmark-folder.md#figures)).
With a headless Chrome or Chromium at hand (and ffmpeg for a motion figure):

```bash
python -m yavih.headers <name> --chrome <chrome>     # writes assets/header.png and assets/header.src.sha256
python -m yavih.previews <name> --suggest --write    # drafts assets/preview.yaml: check that its rows show the task
python -m yavih.previews <name> --chrome <chrome>    # renders the figures from the staged data + assets/preview.src.json
```

Edit the drafted `rows` when the draw misrepresents the task (a silent clip, an unreadable frame), and keep to the
pixels-and-licences rule (a few downscaled stills, at most 5 s of media; the `classes` kind for data whose licence
forbids redistribution). Without Chrome, take `assets/header.png` from the pull request's `render` artifact and write
the sha file with `python -m yavih.headers <name> --html-only` (do not commit the `assets/header.html` it also writes);
without the data, Chrome or ffmpeg, commit the spec only and say so: the maintainer renders the figures where the data
is staged, before or after the merge.

**Done when:** `yavih bench lint <name>` reports neither `W_HEADER_MISSING` nor `W_HEADER_STALE`, no `E_PREVIEW_SPEC`
and, where you rendered, no `W_PREVIEW_*` or `W_ASSET_SIZE`.

## 12. Synthetic trial

```bash
yavih bench trial <name> --synthetic --readout-fast
```

runs the whole chain (conformance fixture, stand-in, oracle bridge, `bridge check`, extract, validate, probe, report)
in process on a generated stand-in of the folder ([CLI](cli.md#bench-trial---synthetic)). Beyond the conformance
stage (which runs the real folder's scoring path, `eval.py` and `external` included), it does not exercise the
real data; step 13 does. A scorer no stand-in covers (a folder's own scorer without a core family or `testing.py`,
`stream`) runs the `conformance` stage and records the rest `not_applicable`. When the conformance stage is
`skipped` as well (the authors' package is not installed here), the trial ends `trial UNVERIFIED`
(`E_TRIAL_UNVERIFIED`, exit 3): nothing was checked, so install the package `setup.md` "## Dependencies" names and run
it again.

**Done when:** it exits 0 with `trial ok` (`data.verdict` `ok`), every stage in `data.stages` is `ok` (or, for a scorer
no stand-in covers, `conformance` is `ok` and the rest `not_applicable`; better, ship a `testing.py` stand-in), and the
headline clears its floor (or, for a headline without a floor, its `metrics.chance` level; a lower-is-better headline, whose
`eval.py` `METRICS` entry says `higher_is_better=False`, clears it from below). `trial UNVERIFIED` is never done.

## 13. Trial run with a fresh agent (required)

A fresh agent with only the built wheel, the shipped skill and the folder exported as an offline catalog (`python -m
yavih.catalog --export DIR <name>`, which it fetches with `yavih bench fetch <name> --from DIR`) sets the benchmark
up and runs a toy model through it, on a small sample of the real data. The protocol, the worker prompt, the report template and the pass
criteria are in [trial run](trial-run.md).

**Done when:** the report meets every reviewer criterion of [trial run](trial-run.md#reviewer-criteria), the
friction it found is fixed in the branch (or explained), and the budgets are within 2× of the measured values or
updated.

## 14. The pull request

```bash
git push -u origin bench/<name>
gh pr create --repo Bizilizi/yavih --title "Add <name> benchmark" --label benchmark --body-file pr-body.md
```

The body follows this template. It has no checklist: what it states is checked by CI and by the trial report.

````markdown
## Summary

<name>: <the task in one sentence>. Readout `<readout>`, headline `<metric>`, readings <a / v / av>.
Splits and frozen rows: <train n / eval n>. Scaffolded from `<like>`.

## Source and licence

<upstream URLs, the pinned revision, the licence, which upstream files the manifest is frozen from (with sha256)>

## Grounding

<one line per part the folder has (scorer | procedure | readout): the rung, the project, its repository URL and
commit, upstream files -> folder files, the candidates considered and why not; then every setting that moves a
number and does not come from the benchmark's own source, with where it comes from; what yavih tooling lacks for
this benchmark, or "nothing">

## Obtain tier

`<tier>`: <who must act and how, as in `obtain.how`; media fetched clip by clip from a public platform: which one
and how many clips>

## Budgets

| key | value | measured on |
|---|---|---|
| `media_gb` | <x> | <staged copy> |
| `extract_min_per_1k_clips_ref` | <x> | <model, GPU, decode workers> |
| `probe_minutes_ref` | <readout: x> | <GPU> |

## Trial report

<the trial-run report, pasted verbatim>

## Figures

<the rendered header and figures (assets/header.png, assets/preview.png, a motion GIF), or a link to the `render`
artifact of this pull request; "spec only" and why when the figures are not rendered>
````

**Done when:** the pull request is open with that title, the `benchmark` label and the filled body.

## 15. What CI runs

| workflow | check | what it runs |
|---|---|---|
| `ci.yml` | ruff | `ruff check src tests benchmarks` on Python 3.12 |
| `ci.yml` | pytest (pull request, Python 3.12) | a pull request that changes only `benchmarks/`: `yavih bench lint` and the tests of the changed folders, plus the repository checks that read every folder (each folder's lint, on conformance verdicts cached across runs; the docs; the catalog); anything else changed: those repository checks with the hashing and internal-reference tests |
| `ci.yml` | benchmark pull request (one folder only) | a pull request labelled `benchmark` changes exactly one folder and nothing else |
| `render.yml` | render the header images and figures | on pull requests touching `benchmarks/**` or the design: renders every header and its contact sheet, reports stale headers and figures, and tiles the committed figures into a second contact sheet, all in the `render` artifact (never fails; no data in CI, so figures are not re-rendered there) |

After the merge, `catalog.yml` regenerates `catalog/index.json` and the tables on `main`. The whole suite on every
supported Python version and the wheel's smoke test run on a release tag ([releasing](releasing.md#continuous-integration)).

**Done when:** every check of the pull request is green.

## Grounding the evaluation

Do not write an evaluation from the paper's text when an implementation of it exists. Every part of a folder's
evaluation is grounded in one named implementation, chosen by the ladder below, and the folder says which one.
yavih is a community-driven evaluation repository: it carries other people's evaluations faithfully and credits
them.

A benchmark that belongs to a suite ([suites](suites.md)) is grounded in that suite's implementation of it. The
ladder is for every other benchmark, and for a suite member the suite's code does not cover.

### The parts of an evaluation

An evaluation can have up to three parts, and each is grounded on its own: they often have different sources.

| part | what it is | example |
|---|---|---|
| **scorer** | what turns the model's outputs and the ground truth into the number: metrics, answer parsing, aggregation | TAP-Vid's `compute_tapvid_metrics`; the DAVIS J and F measures; MVBench's `check_ans` |
| **procedure** | a training-free computation between the model's features and the scorer's input | label propagation of the first-frame mask for DAVIS |
| **readout** | a trained head on frozen features, with its loss and training recipe, where no core scorer fits | a temporal detection head for an event-localization benchmark |

A benchmark's authors usually publish the scorer and rarely the other two (their own model is often trained end to
end). The scorer is then official and the procedure or readout comes from a reference project.

### The ladder

For each part, take the first rung that applies.

| rung | the implementation | what the folder does |
|---|---|---|
| 1 | **official, released as a wheel**: the benchmark authors' code on PyPI, installed with `pip install <name>==<version>`, whose module that computes the number imports in a current model environment | imports it: an `external` entry in `benchmark.yaml`, every call through `yavih.external.require(name, pip, version_pin)`, which asserts the import and the version |
| 2 | **official, not a released wheel**: the authors' code exists as a repository, scripts or a notebook | copies it into the folder |
| 3 | **a reference implementation**: no official code for this part; the part as a well-recognised project implements it (see "Choosing the reference") | copies it into the folder, also when the reference is an installable package |
| 4 | **the paper only**: no usable implementation anywhere | writes it from the paper and, where the paper is silent, from common sense applied to what the benchmark wants to measure; says so, choice by choice. The pull request lists where you looked. |

**Official** means the code the benchmark's own release points to: its paper, its dataset card, its README. A later
script by the same group, in another repository, is a rung-3 candidate.

**Why copying is the default.** Only a released wheel is imported. An agent that sets a benchmark up will run
`pip install <name>==<version>`; asked to install from a git URL, many agents refuse and hand the step to a
person, which breaks the one thing yavih promises: that the agent does the wiring. Copied code also sits in the
folder where it can be read, diffed against its source and audited. So official code is rung 2 whenever:

- it is not on PyPI: a repository that only installs from git (`pip install git+<url>`), even with a
  `pyproject.toml` or `setup.py`; a notebook; a script inside a model repository (`yavih bench lint` warns
  `W_EXTERNAL_NOT_RELEASED` for any `external` that installs from a repository, a URL or a path; `nyuv2_depth`
  copies Probe3D's `evaluate_depth` into `probe3d_metrics.py` instead of installing it);
- it is on PyPI, but the module that computes the number imports frameworks a torch environment should not need
  for it (TensorFlow, JAX), or its pins exclude a current numpy or torch and `--no-deps` does not get around them;
- its authors document the file as stand-alone and meant to be copied.

**Glue around an import.** A rung-1 package often keeps part of the evaluation outside the importable functions: a
headline formula in a command-line script, a loop that reads result files from disk. That glue is transcribed into
`eval.py` and cited like copied code.

### Choosing the reference (rung 3)

The reference is the implementation a reader of a recent paper would expect the number to come from. In order:

1. It implements **this part for this benchmark**, with public code that can be read at a pinned commit. A project
   that reports the benchmark without releasing that code is named as a user of the convention, never as the source.
2. It is **well recognised**: the code of a widely cited model from a major venue or a major lab, or the evaluation
   toolkit the field reports with.
3. It is **recent**: prefer the newest project that satisfies 1 and 2, since it shows the convention in use today.
   When its file is a copy of an older one with the scored computation unchanged, take the older file as the source
   and name the recent project as its user. A file that rewrites the computation is itself the source.
4. Between equals, prefer the one whose evaluation is closest to how yavih will run the benchmark (a frozen backbone
   with a readout for a probe benchmark; the model's own answers for a question-answering benchmark), then the one
   whose code needs the fewest changes to run inside a folder.

When the best-recognised project's code is missing or incomplete, the next well-recognised project with complete
code is the reference, and the pull request says so. A readout may take its head from one project and its training
recipe from another; each is named. When recognised projects disagree on settings that move the number (context
length, neighbourhood, prompt wording), the folder takes those of the chosen reference and lists the other variants
in `metrics.notes`.

**A readout without a recognised reference.** When no well-recognised project publishes a frozen-backbone readout
for the task (the authors train end to end, the known work released no code, what exists is a little-used
repository), do not copy the little-used one. Take yavih's readout for that kind of task when the core has one and
it fits what the benchmark measures, setting every setting from the benchmark's own source
([the order above](#the-benchmark-defines-the-benchmark)). When the core has none, or it does not fit, the folder
designs the readout itself by rule 3 of that order and says so choice by choice; the pull request names what other
folders could share, so that it can move into the core as tooling later.

Name the candidates you considered and why the chosen one won, in one or two lines each. Reproducing the reference
model's published number is not required: it is often impossible, and it is never a condition for a folder.

### Copying (rungs 2 and 3)

- **Take as much as the benchmark needs**: the scorer and its metrics, split and label handling, answer parsing,
  prompt templates, heads and losses, target construction, post-processing. The folder must be self-sufficient: it
  runs without the upstream repository, and nothing is fetched from it at evaluation time.
- **Keep it recognisable.** Copy functions whole and change only what must change to run in the folder (imports,
  removed dependencies, globals, data in and out). A reader should be able to diff the folder's code against the
  upstream file.
- **Copy it as it is, defects included.** The copied behaviour is the headline, also where it is demonstrably wrong
  (a parser that accepts an empty answer). Nothing is fixed silently: the defect is described in `metrics.notes`,
  the folder adds a diagnostic metric that shows when it matters (an empty-answer rate), and the pull request
  reports it.
- **Say where it came from, in the code.** Every copied file, or copied block in a file, starts with a comment
  naming the project, the repository URL, the commit, the upstream path and the changes made.
- **The licence is not a question.** yavih is an academic, non-commercial project under a broad licence; an
  upstream's licence (none stated, non-commercial, inherited from other code) never stops a copy and is not
  researched. Where the upstream file carries a licence notice, it stays in the copied file.

### Protocol or bridge

Copied code mixes what the benchmark fixes with what the reference chose for its own model. Each piece goes where
yavih keeps it.

| goes into the protocol (`eval.py`, the manifest, `benchmark.yaml`) | becomes a default of `bridge_template.py`, named as the reference's |
|---|---|
| what computes the number, and every setting of it | which frames, how many, at what rate |
| prompt text, system text, an answer prefix, the option format: text the model is handed | how that text is placed in the model's chat template; a bridge that cannot prefill an answer says so in `describe()` |
| the resolution the scorer works at, when a metric is defined in pixels | the resolution, crop and normalisation the model is run at |
| the media form the grounded implementation reads (raw videos with start and end times, or pre-cut clips); another upstream form only when the folder declares it | decoding, batching, the layer tapped, pooling |

A scorer setting counted in the model's own units (a neighbourhood of 12 token cells) depends on the bridge's
resolution and patch size. The folder states that dependence in `metrics.notes`, or restates the setting in pixels
or seconds.

A readout trained on another dataset than the one it is scored on (a point-tracking head trained on synthetic
video) makes that dataset part of the folder: its own prepare step, its source and licence in `setup.md`, and the
folder's `obtain.tier` is the most restrictive of its datasets.

### Acknowledging (every rung)

- `README.md` "How it is scored": one sentence naming whose implementation scores the benchmark, with a link.
- `README.md` "Citation": the BibTeX of the reference project next to the benchmark's own, when it is not the
  benchmark's authors.
- `setup.md` "## Dependencies": per part, the rung, the repository, the commit and which folder files carry the
  copied code (rung 1: the `external[].pip` line, as that section already requires).
- `benchmark.yaml` `metrics.notes`: what computed the number, and the differences from other widely used
  implementations that can move it, so `yavih bench info` and the report say why two published numbers differ.
- The pull request, one line per part the folder has: the rung, the project, its repository and commit, which
  upstream files became which folder files, and the candidates considered.

A part whose origin nobody can establish is not credited: the folder names no source for it rather than a guessed
one.

## Out-of-tree folders

A folder can also live outside the repository: in a directory on `$YAVIH_BENCH_PATH` (or
`$YAVIH_HOME/benchmarks/<name>`), or in a pip-installed benchmark pack that registers its folders under the
entry-point group `yavih.benchmarks`. An out-of-tree folder never shadows a repository folder's name. It follows the
same steps without the pull request: scaffold with `--dir` pointing at that directory, skip steps 11, 14 and 15, and in
the trial run (step 13) hand the worker the folder on `$YAVIH_BENCH_PATH`, or the pack's wheel next to yavih's.
