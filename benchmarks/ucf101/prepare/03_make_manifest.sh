#!/usr/bin/env bash
# ucf101 step 3/3 — re-derive manifest.csv.gz + classes.csv from the staged split lists and compare them with the
# committed files (`--check`: writes nothing), with the presence of every listed UCF-101/<Class>/<clip>.avi, then
# verify the staged media with yavih and write the site's media-info census.
#
#   yavih bench prepare ucf101 03            # media root = $(yavih config get ucf101.media_root)
#   yavih bench prepare ucf101 03 -- --write # re-freeze instead of --check (a git checkout of the repository only)
#
# Success: make_manifest.py prints `--check: manifest.csv identical ... classes.csv identical` and "missing per block
# 0"; `yavih bench verify ucf101 --census` reports status verified and every block 100 % present.
set -euo pipefail
HERE="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
PY=${PY:-python}
MEDIA_ROOT="$(yavih config get ucf101.media_root)"
MODE=--check
[ "${1:-}" = --write ] && MODE=

"$PY" "$HERE/make_manifest.py" --media-root "$MEDIA_ROOT" $MODE
got=$(zcat "$HERE/manifest.csv.gz" | sha256sum | cut -d' ' -f1)   # benchmark.yaml manifest.sha256 is over the decompressed bytes
[ "$got" = 49b02431d1c5c3884fddadbad635ff8fdfca305b1d97a04696ea731e6e16349d ] || { echo "FAIL: manifest sha256 $got" >&2; exit 1; }
echo "10cb11d7ce5c035bddce6644e21b3cca1b242391e3eedcf1606389275647c6a4  $HERE/classes.csv" | sha256sum -c -
YAVIH_DATA__UCF101__MEDIA_ROOT="$MEDIA_ROOT" yavih bench verify ucf101 --census
