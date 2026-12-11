#!/usr/bin/env bash
# ravdess_emotion step 3/3 — re-derive manifest.csv.gz + classes.csv from the staged member list and compare them
# with the committed files (`--check`: writes nothing), then verify the staged media with yavih and write the site's
# media-info census.
#
#   yavih bench prepare ravdess_emotion 03            # media root = $(yavih config get ravdess_emotion.media_root)
#   yavih bench prepare ravdess_emotion 03 -- --write # re-freeze instead of --check (a git checkout of the repository only)
#
# Success: make_manifest.py prints `--check: manifest.csv identical ... classes.csv identical`;
# `yavih bench verify ravdess_emotion --census` reports status verified and 288/288 present in each of fold0 … fold4.
set -euo pipefail
HERE="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
PY=${PY:-python}
MEDIA_ROOT="${ROOT:-$(yavih config get ravdess_emotion.media_root)}"
MODE=--check
[ "${1:-}" = --write ] && MODE=

"$PY" "$HERE/make_manifest.py" --media-root "$MEDIA_ROOT" $MODE > /dev/null
got=$(zcat "$HERE/manifest.csv.gz" | sha256sum | cut -d' ' -f1)   # benchmark.yaml manifest.sha256 is over the decompressed bytes
[ "$got" = 8168b536b46762ee70f6f889585322a63ae96c91a9dfeb7b2076d04921db513d ] || { echo "FAIL: manifest sha256 $got" >&2; exit 1; }
echo "249ec2f73181a8709801f6dc6457534e2a5aca0fd6d046e9d6cb2f3d592da648  $HERE/classes.csv" | sha256sum -c -
YAVIH_DATA__RAVDESS_EMOTION__MEDIA_ROOT="$MEDIA_ROOT" yavih bench verify ravdess_emotion --census
