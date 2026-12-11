#!/usr/bin/env bash
# LibriCount step 3/3 — re-derive manifest.csv.gz + classes.csv from the archive (its file list and annotation jsons)
# with the staged wavs' presence and header facts checked, compare them with the committed files (--check), then
# verify the staged media with yavih (presence per fold, a read sample, the media-info table).
#
#   yavih bench prepare libricount 03                  # media root = $(yavih config get libricount.media_root)
#   yavih bench prepare libricount 03 -- --hear-archive "$(yavih config get libricount.media_root)/hear/hear2021-libricount-v1.0.0-hear2021-full-48000.tar.gz"
#                                                      # optional: compare with HEAR's own fold files instead
#
# Needs step 01 (the archive and test/). `make_manifest.py --no-media --metadata LibriCount10-0dB.zip` re-derives
# from the archive alone.
set -euo pipefail
FOLDER="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
PY=${PY:-python}
MEDIA_ROOT="${ROOT:-$(yavih config get libricount.media_root)}"

if [ "$#" -gt 0 ]; then
  "$PY" "$FOLDER/make_manifest.py" "$@"
  exit
fi
"$PY" "$FOLDER/make_manifest.py" --media-root "$MEDIA_ROOT" --check
YAVIH_DATA__LIBRICOUNT__MEDIA_ROOT="$MEDIA_ROOT" yavih bench verify libricount --json
