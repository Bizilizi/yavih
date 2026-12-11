#!/usr/bin/env bash
# FSDKaggle2018 step 3/3 — re-derive manifest.csv.gz + classes.csv from the staged metadata and WAV headers
# and compare them with the committed files (make_manifest.py --check: writes nothing), then verify the
# staged media with yavih and write the media-info census.
#
#   bash 03_make_manifest.sh             # media root = $(yavih config get fsd18_kaggle.media_root)
#   ROOT=/path/to/fsd18_kaggle bash 03_make_manifest.sh
#
# Needs the tree of step 2 and a python with soundfile. Extra arguments go to make_manifest.py.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python}
ROOT="${ROOT:-$(yavih config get fsd18_kaggle.media_root)}"

"$PY" "$HERE/../make_manifest.py" --media-root "$ROOT" --check "$@" > /dev/null
got=$(zcat "$HERE/../manifest.csv.gz" | sha256sum | cut -d' ' -f1)   # manifest.sha256 is over the decompressed bytes
[ "$got" = 73a202317ea89efda353c514b72f4dff0ca2b3412b6f1e6ebc1d5db996675bda ] || { echo "FAIL: manifest sha256 $got" >&2; exit 1; }
echo "acd4e8d022df5453d5977574c54529de55e5160eb69478d6eb5417a1e13bc54b  $HERE/../classes.csv" | sha256sum -c -
YAVIH_DATA__FSD18_KAGGLE__MEDIA_ROOT="$ROOT" yavih bench verify fsd18_kaggle --census --json
