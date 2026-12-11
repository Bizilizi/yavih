#!/usr/bin/env bash
# charades step 3/3 — re-derive manifest.csv.gz + classes.csv from the staged annotation files (Charades/) and compare
# them with the committed files (`--check`: writes nothing), with the presence of every listed
# Charades_v1_480/<id>.mp4, then verify the staged media with yavih and write the site's media-info census.
#
#   yavih bench prepare charades 03            # media root = $(yavih config get charades.media_root)
#   yavih bench prepare charades 03 -- --write # re-freeze instead of --check (a git checkout of the repository only)
#
# Success: make_manifest.py prints `--check: manifest.csv identical ... classes.csv identical` and "missing per split
# 0"; `yavih bench verify charades --census` reports status verified, train 7811/7811 and test 1814/1814 present.
set -euo pipefail
HERE="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
PY=${PY:-python}
MEDIA_ROOT="$(yavih config get charades.media_root)"
MODE=--check
[ "${1:-}" = --write ] && MODE=

"$PY" "$HERE/make_manifest.py" --media-root "$MEDIA_ROOT" $MODE
got=$(zcat "$HERE/manifest.csv.gz" | sha256sum | cut -d' ' -f1)   # benchmark.yaml manifest.sha256 is over the decompressed bytes
[ "$got" = 1669957bee33aa74d7a3fee87a0e868ed84ef301b7149f5d9783f7aadce8f34d ] || { echo "FAIL: manifest sha256 $got" >&2; exit 1; }
echo "729f42dc20a93fc083c500deac0b04686be4670e44bf18e792f6c48871bec53d  $HERE/classes.csv" | sha256sum -c -
YAVIH_DATA__CHARADES__MEDIA_ROOT="$MEDIA_ROOT" yavih bench verify charades --census
