#!/usr/bin/env bash
# FMA small step 2/3 — verify the extracted archive: 8 000 mp3 under fma_small/, every one equal to the sha1 the
# archive's own fma_small/checksums lists (`sha1sum -c`), and the pinned sha256 of checksums and tracks.csv.
#
#   yavih bench prepare fma_small_genre 02            # media root = $(yavih config get fma_small_genre.media_root)
#   ROOT=/path/to/datasets/fma yavih bench prepare fma_small_genre 02
#
# Reads the 7.98 GB of mp3 once (a few minutes on a network file system). Three mp3s are a few hundred bytes of
# tags without audio (099134, 108925, 133297; excluded from the manifest): they match their checksums too.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get fma_small_genre.media_root)}"
echo "f73260fd112b8cd42bcd4f7c8918fc66b19d9d4c7b97f4faedce524b59e95d6b  $ROOT/fma_metadata/tracks.csv" | sha256sum -c -
echo "d383729de53444db45da2de2807c22fb78a06e4ed329065b619dcae92a342106  $ROOT/fma_small/checksums" | sha256sum -c -
n=$(find "$ROOT/fma_small" -name '*.mp3' | wc -l)
[ "$n" -eq 8000 ] || { echo "FAIL: $n mp3 under $ROOT/fma_small, expected 8000; delete $ROOT/fma_small and rerun step 01" >&2; exit 1; }
(cd "$ROOT/fma_small" && sha1sum -c --quiet checksums) || { echo "FAIL: some mp3 differ from fma_small/checksums; delete $ROOT/fma_small and rerun step 01" >&2; exit 1; }
echo "=== OK: 8000 mp3 match fma_small/checksums; next: yavih bench prepare fma_small_genre 03 ==="
