#!/usr/bin/env bash
# Gunshot Triangulation step 3/3 — re-derive manifest.csv.gz + classes.csv from HEAR's fold files with the staged
# clips' presence and header facts checked, compare them with the committed files (--check), then verify the staged
# media with yavih (presence per fold, a read sample, the media-info table).
#
#   yavih bench prepare gunshot_triangulation 03       # media root = $(yavih config get gunshot_triangulation.media_root)
#
# Needs steps 01 (HEAR's archive under hear/) and 02 (the clips under clips/).
# `make_manifest.py --no-media --metadata <HEAR's archive>` re-derives from the archive alone.
set -euo pipefail
FOLDER="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
PY=${PY:-python}
MEDIA_ROOT="${ROOT:-$(yavih config get gunshot_triangulation.media_root)}"

if [ "$#" -gt 0 ]; then
  "$PY" "$FOLDER/make_manifest.py" "$@"
  exit
fi
"$PY" "$FOLDER/make_manifest.py" --media-root "$MEDIA_ROOT" --check
YAVIH_DATA__GUNSHOT_TRIANGULATION__MEDIA_ROOT="$MEDIA_ROOT" yavih bench verify gunshot_triangulation --json
