#!/usr/bin/env bash
# MInDS-14 step 3/3 — re-freeze manifest.csv.gz + classes.csv (byte-identical to the committed files) from the csvs
# of the pinned MInDS-14.zip, checking that the 6 951 wavs step 02 extracted are present with 8 kHz mono WAV
# headers, then verify the staged media with yavih.
#
#   yavih bench prepare minds14_intent 03               # media root = $(yavih config get minds14_intent.media_root)
#   yavih bench prepare minds14_intent 03 -- --check    # re-derive and compare, write nothing
#
# `make_manifest.py --no-media --metadata <MInDS-14.zip | text.zip>` re-freezes from the csvs alone.
set -euo pipefail
FOLDER="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
PY=${PY:-python}
MEDIA_ROOT="${ROOT:-$(yavih config get minds14_intent.media_root)}"

"$PY" "$FOLDER/make_manifest.py" --media-root "$MEDIA_ROOT" "$@" > /dev/null
# sha256 is over the DECOMPRESSED manifest; compare the digest of the zcat stream.
got=$(zcat "$FOLDER/manifest.csv.gz" | sha256sum | cut -d' ' -f1)
[ "$got" = 0b0478095b969430d2a2259c099d9c49ce36fab3c0c196e7f836045953312427 ] || { echo "FAIL: manifest sha256 $got" >&2; exit 1; }
echo "manifest.csv (decompressed): OK"
echo "f04cd58dff79eee85f76cdd1402a84cdda2871d77bcb4c850cd628736cf0ff40  $FOLDER/classes.csv" | sha256sum -c -
YAVIH_DATA__MINDS14_INTENT__MEDIA_ROOT="$MEDIA_ROOT" yavih bench verify minds14_intent --json
