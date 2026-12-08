# Versioning and releasing

## Versions

The package version comes from git tags through setuptools-scm; there is no version string to edit.

| build from | version |
|---|---|
| the tag `vX.Y.Z` | `X.Y.Z` |
| a commit after it | `X.Y.(Z+1).devN+g<commit>` (plus a date suffix when the tree is dirty) |
| a tree without git metadata (not an sdist) | `0.0.0` |

At build or editable-install time setuptools-scm writes `src/yavih/_version.py` (never committed) with the
version, the full source commit and a dirty flag. `yavih.__version__` reads it; `yavih.buildinfo.commit()`
(exposed as `yavih.versions.GIT_HASH`) reports the commit of a checkout (`git rev-parse HEAD`, `+dirty` when
tracked files are modified) or the commit recorded in an installed wheel. Every sidecar, `_meta.json`,
`result.json` and results file records both, so any artefact names the code that wrote it. Neither ever
enters a hash: the package version is provenance, while the [version constants](hashing.md#version-constants)
in `yavih.versions` (feature format, schemas, readout versions) are what decide compatibility.

Bump a version constant in `yavih.versions` when its payload changes, independently of the release
number. Releases follow semantic versioning for the Python API, the CLI and the on-disk formats.

## Continuous integration

`.github/workflows/ci.yml` runs in three sizes, so that a regular commit costs little and a release is proven in
full:

| when | what runs |
|---|---|
| a push to `main` | **ruff** on `src`, `tests` and `benchmarks` |
| a pull request | ruff and a quick **pytest** on Python 3.12: when only `benchmarks/` changed, `yavih bench lint` and the tests of the changed folders plus the repository checks that read every folder (`tests/test_packaged_folders.py`, `tests/test_docs.py`, `tests/test_catalog.py`); otherwise those repository checks with `tests/test_hashing.py` and `tests/test_no_internal_refs.py` |
| a tag `vX.Y.Z`, or a manual run (Actions -> CI -> Run workflow, on any ref) | the full pipeline: ruff, the whole suite (`pytest tests benchmarks`) on Python 3.10 through 3.14, and **package** |

- **pytest** runs with CPU torch and ffmpeg, without benchmark data (tests that need staged media skip), after
  `python -m yavih.doctables --write` (CI writes the generated tables; a contributor never does). The conformance
  verdicts `bench lint` computes are kept across runs (`CONFORMANCE_CACHE_DIR`, keyed on the core's sources and each
  folder's content), so an unchanged folder costs no scoring;
- **package**: builds the sdist and wheel, runs `twine check --strict`, asserts that the wheel ships the core only
  (no benchmark folder, no `.pyc`, but `_version.py`), installs it into a clean venv without torch and, from an empty
  directory, runs `yavih --version`, `yavih bench list`, `yavih bench lint --all` on the repository folders through
  `YAVIH_BENCH_PATH`, `yavih bench fetch esc50 --from <checkout>` and `yavih bench files esc50`.

`.github/workflows/catalog.yml` runs after every push to `main`: it regenerates `catalog/index.json`
(`python -m yavih.catalog --write`, then `--check`) and the generated tables, and commits them when they changed
([catalog](catalog.md)).

`.github/workflows/render.yml` runs on pull requests that touch `benchmarks/`, `assets/design/`,
`assets/benchmark-header/` or the renderers (`src/yavih/{design,headers,previews}.py`), and on demand, with read-only
permissions: it renders every folder's header image with the runner's Chrome (`python -m yavih.headers --all
--contact-sheet headers-contact-sheet.png`), reports the headers and figures that are not current (`--check`, information
only), tiles the committed figures (`python -m yavih.previews --all --contact-sheet previews-contact-sheet.png
--committed`; CI has no benchmark data, so figures are never re-rendered there) and uploads the images and both
contact sheets as the `render` artifact. It never fails on a stale or missing image (lint warns about both): a
folder's PNG is committed in its `assets/`, and a contributor without Chrome takes it from the artifact and writes its
sha file with `python -m yavih.headers <name> --html-only`.

## Cutting a release

1. Run the full pipeline on `main` by hand (Actions -> CI -> Run workflow) and wait for it to pass: a push to
   `main` runs ruff only. Make sure the docs describe the code being released.
2. Tag and push:

   ```bash
   git tag -a vX.Y.Z -m "yavih X.Y.Z"
   git push origin vX.Y.Z
   ```

3. `.github/workflows/release.yml` takes over:
   - **build**: checks out the tag with full history, builds the sdist and wheel, checks that both file
     names carry exactly the tag's version, runs `twine check --strict`, and smoke-tests the wheel without
     torch (`yavih --version` must print the tag's version, `yavih bench lint --all` must pass);
   - **pypi**: publishes to PyPI through trusted publishing (OIDC, environment `pypi`; no API token is
     stored anywhere). An already published version is skipped, so a re-run only refreshes the GitHub
     Release;
   - **github-release**: creates the GitHub Release `yavih X.Y.Z` for the tag with the built files attached
     and notes generated by GitHub from the pull requests merged since the previous tag (categorized by
     label, see `.github/release.yml`). For an existing release it re-uploads the files and leaves the
     notes alone.

To re-run the release for an existing tag: Actions → Release → Run workflow, with `tag = vX.Y.Z`.

Release notes are GitHub's generated notes; there is no changelog file. Label pull requests (`breaking`,
`enhancement`, `bug`, `benchmark`, `documentation`) so they land in the right section (`skip-changelog` leaves one out), and edit the
generated notes on the release page when a change needs more words (for example a new benchmark
protocol version or a feature-format bump users must act on).

## One-time setup

- On PyPI, add a trusted publisher for the project `yavih`: owner `Bizilizi`, repository `yavih`, workflow
  `release.yml`, environment `pypi` (a "pending publisher" before the first upload).
- On GitHub, create the environment `pypi` under Settings → Environments (optionally with required
  reviewers).
- Create the labels used by `.github/release.yml`.
