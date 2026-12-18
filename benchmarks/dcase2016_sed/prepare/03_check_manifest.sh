#!/usr/bin/env bash
# dcase2016_sed step 3/3: re-derive the manifest from the staged annotation files (and check every wav's header)
# and compare it with the committed one (writes nothing), then let yavih verify the staged media.
#
#   yavih bench prepare dcase2016_sed 03                 # root = $(yavih config get dcase2016_sed.media_root)
#   ROOT=/path/to/datasets/dcase2016_sed yavih bench prepare dcase2016_sed 03
set -euo pipefail
FOLDER="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
ROOT="${ROOT:-$(yavih config get dcase2016_sed.media_root)}"
PY=${PY:-python}
"$PY" "$FOLDER/make_manifest.py" --media-root "$ROOT" --check > /dev/null
echo "=== $(date -Is) MANIFEST_OK (re-derived from $ROOT/annotation, identical to the committed manifest.csv.gz)"
YAVIH_DATA__DCASE2016_SED__MEDIA_ROOT="$ROOT" yavih bench verify dcase2016_sed --census
