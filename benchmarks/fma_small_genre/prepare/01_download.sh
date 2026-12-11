#!/usr/bin/env bash
# FMA small step 1/3 — download the two official archives from the FMA object store (linked from the
# github.com/mdeff/fma README), check their sha256, and extract them into the media root. No account or agreement.
#
#   yavih bench prepare fma_small_genre 01            # media root = $(yavih config get fma_small_genre.media_root)
#   ROOT=/path/to/datasets/fma yavih bench prepare fma_small_genre 01
#
# Sizes: fma_small.zip 7 679 594 875 B, fma_metadata.zip 358 412 441 B (8.04 GB); extracted, fma_small/ is 7.98 GB
# (8 000 mp3 + checksums + README.txt) and fma_metadata/ 1.46 GB. The zips stay in $ROOT/downloads/ (delete them
# after step 02 to save 8 GB). The archives are extracted with Python's zipfile: some unzip builds reject their
# compression method (mdeff/fma issue 5). Downloads resume (curl -C -); a finished step is skipped.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get fma_small_genre.media_root)}"
PY=${PY:-python}
BASE=https://os.unil.cloud.switch.ch/fma
mkdir -p "$ROOT/downloads"

fetch() {  # name sha256
  local f="$ROOT/downloads/$1"
  if [ -f "$f.ok" ]; then echo "=== $1 already downloaded and checked ==="; return; fi
  echo "=== $(date -Is) downloading $BASE/$1 ==="
  curl -fL --retry 5 -C - -o "$f" "$BASE/$1"
  echo "$2  $f" | sha256sum -c -
  touch "$f.ok"
}
fetch fma_metadata.zip d9527a5297a65da31c5676484d5047c3e2b8a8060ce72a46e26158be736bf265
fetch fma_small.zip f923bbef327820456d50965c3c320c3c7b6dab8456449429fd78f7ec96a5d02c

extract() {  # zip marker
  if [ -f "$ROOT/$2" ]; then echo "=== $1 already extracted ($2 present) ==="; return; fi
  echo "=== $(date -Is) extracting $1 into $ROOT ==="
  "$PY" -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$ROOT/downloads/$1" "$ROOT"
}
extract fma_metadata.zip fma_metadata/features.csv   # the last member of each archive: an interrupted extraction reruns
extract fma_small.zip fma_small/155/155066.mp3

echo "f73260fd112b8cd42bcd4f7c8918fc66b19d9d4c7b97f4faedce524b59e95d6b  $ROOT/fma_metadata/tracks.csv" | sha256sum -c -
echo "d383729de53444db45da2de2807c22fb78a06e4ed329065b619dcae92a342106  $ROOT/fma_small/checksums" | sha256sum -c -
echo "=== $(date -Is) OK: $ROOT/fma_small and $ROOT/fma_metadata; next: yavih bench prepare fma_small_genre 02 ==="
