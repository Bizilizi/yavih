#!/usr/bin/env bash
# UrbanSound8K step 3/3 — re-freeze manifest.csv.gz + classes.csv (byte-identical to the committed files) and
# verify the staged media with yavih.
#
#   yavih bench prepare urbansound8k 03              # media root = $(yavih config get urbansound8k.media_root)
#   ROOT=/path/to/datasets/urbansound8k yavih bench prepare urbansound8k 03
#   yavih bench prepare urbansound8k 03 -- --check   # re-derive and compare, write nothing
#
# Needs the extracted tree of step 1: metadata/UrbanSound8K.csv (sha256 pinned in make_manifest.py) and audio/ for
# presence and WAV headers. `--no-media --metadata <UrbanSound8K.csv>` re-freezes from the metadata alone.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
MEDIA_ROOT="${ROOT:-$(yavih config get urbansound8k.media_root)}"

"$PY" "$HERE/../make_manifest.py" --media-root "$MEDIA_ROOT" "$@"
# sha256 is over the DECOMPRESSED manifest; compare the digest of the zcat stream.
got=$(zcat "$HERE/../manifest.csv.gz" | sha256sum | cut -d' ' -f1)
[ "$got" = bceed55944f204cabec311eb1a893a3d2fa2ab08c65e9d432637a280a171a628 ] || { echo "FAIL: manifest sha256 $got" >&2; exit 1; }
echo "manifest.csv (decompressed): OK"
echo "7c6c7f1314148dd93d48495c2b2503ffd898d51e3bc8c8d8bebfde0fd4b98850  $HERE/../classes.csv" | sha256sum -c -
YAVIH_DATA__URBANSOUND8K__MEDIA_ROOT="$MEDIA_ROOT" yavih bench verify urbansound8k --json
