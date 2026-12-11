#!/usr/bin/env bash
# VoxLingua107 step 3/3 — re-freeze manifest.csv.gz + classes.csv (byte-identical to the committed files) from the
# member list of dev.zip, with the 972 staged wavs checked for presence and headers, then verify the staged media
# with yavih.
#
#   yavih bench prepare voxlingua107 03               # media root = $(yavih config get voxlingua107.media_root)
#   yavih bench prepare voxlingua107 03 -- --check    # re-derive and compare, write nothing
#
# Needs the wavs of step 01 and $ROOT/dev.zip (sha256 54c352d2…) or, when the archive was deleted (KEEP_ZIP=0), the
# list of its member names that step 01 wrote next to it ($ROOT/dev.zip.members, digest-checked by make_manifest.py).
set -euo pipefail
FOLDER="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
PY=${PY:-python}
MEDIA_ROOT="${ROOT:-$(yavih config get voxlingua107.media_root)}"

if [ ! -f "$MEDIA_ROOT/dev.zip" ] && [ -f "$MEDIA_ROOT/dev.zip.members" ]; then
  set -- --metadata "$MEDIA_ROOT/dev.zip.members" "$@"
fi
"$PY" "$FOLDER/make_manifest.py" --media-root "$MEDIA_ROOT" "$@"
# sha256 is over the DECOMPRESSED manifest; compare the digest of the zcat stream.
got=$(zcat "$FOLDER/manifest.csv.gz" | sha256sum | cut -d' ' -f1)
[ "$got" = 817528b0349229658cafdbf982503e73f62e531593aec6a92dc7f7e81e964fab ] || { echo "FAIL: manifest sha256 $got" >&2; exit 1; }
echo "manifest.csv (decompressed): OK"
echo "1c7f8e3bf5491aa1c8e72649cfcad8236f5e69d00234461f1b22def0b3a01d42  $FOLDER/classes.csv" | sha256sum -c -
YAVIH_DATA__VOXLINGUA107__MEDIA_ROOT="$MEDIA_ROOT" yavih bench verify voxlingua107 --json
