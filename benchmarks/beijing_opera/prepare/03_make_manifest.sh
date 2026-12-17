#!/usr/bin/env bash
# Beijing Opera step 3/3 — re-derive manifest.csv.gz + classes.csv from the archive's file list with the staged wavs'
# presence and header facts checked, compare them with the committed files (--check), then verify the staged media
# with yavih (presence per fold, a read sample, the media-info table).
#
#   yavih bench prepare beijing_opera 03                  # media root = $(yavih config get beijing_opera.media_root)
#   yavih bench prepare beijing_opera 03 -- --hear-archive "$(yavih config get beijing_opera.media_root)/hear/hear2021-beijing_opera-v1.0-hear2021-full-48000.tar.gz"
#                                                         # optional: compare with HEAR's own fold files instead
#
# Needs step 01 (the archive and the unpacked wavs). `make_manifest.py --no-media --metadata
# beijing_opera_percussion_instrument_1.0.zip` re-derives from the archive alone.
set -euo pipefail
FOLDER="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
PY=${PY:-python}
MEDIA_ROOT="${ROOT:-$(yavih config get beijing_opera.media_root)}"

if [ "$#" -gt 0 ]; then
  "$PY" "$FOLDER/make_manifest.py" "$@"
  exit
fi
"$PY" "$FOLDER/make_manifest.py" --media-root "$MEDIA_ROOT" --check
YAVIH_DATA__BEIJING_OPERA__MEDIA_ROOT="$MEDIA_ROOT" yavih bench verify beijing_opera --json
