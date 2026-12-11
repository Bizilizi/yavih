#!/usr/bin/env bash
# FMA small step 3/3 — re-derive manifest.csv.gz + classes.csv from the staged tracks.csv and check them against the
# committed files (--check: nothing is written), then verify the staged media with yavih and write the media-info
# census.
#
#   yavih bench prepare fma_small_genre 03            # media root = $(yavih config get fma_small_genre.media_root)
#   yavih bench prepare fma_small_genre 03 -- --no-media --metadata /path/to/fma_metadata/tracks.csv
#
# Extra arguments go to make_manifest.py after --check (its docstring is the re-freeze recipe:
# `yavih bench show fma_small_genre make_manifest`).
set -euo pipefail
PY=${PY:-python}
ROOT="${ROOT:-$(yavih config get fma_small_genre.media_root)}"
"$PY" "$FOLDER/make_manifest.py" --media-root "$ROOT" --check "$@" > /dev/null
YAVIH_DATA__FMA_SMALL_GENRE__MEDIA_ROOT="$ROOT" yavih bench verify fma_small_genre --census
