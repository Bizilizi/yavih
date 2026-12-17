#!/usr/bin/env bash
# Extract <media_root>/raw/dev.tar.gz into <media_root>/dev/{O1,O2,O3}/<scene>/<movie>/ (scene/ PNG frames, depth/,
# masks/, status.json): 108 360 files, 3.1 GB. Skips the extraction when all 360 status.json are already there.
# Usage: yavih bench prepare intphys2019 02   (ROOT=<dir> overrides the media_root)
set -euo pipefail
ROOT="${ROOT:-$(yavih config get intphys2019.media_root)}"
F="$ROOT/raw/dev.tar.gz"
[ -f "$F.ok" ] || { echo "$F is not verified: run yavih bench prepare intphys2019 01 first" >&2; exit 2; }
n="$(find "$ROOT/dev" -name status.json 2>/dev/null | wc -l || true)"
if [ "$n" = "360" ]; then
  echo "dev/: already extracted (360 movies)"
else
  echo "dev/: extracting $F"
  tar -xzf "$F" -C "$ROOT"
  n="$(find "$ROOT/dev" -name status.json | wc -l)"
  [ "$n" = "360" ] || { echo "dev/: $n status.json after extraction, expected 360" >&2; exit 4; }
fi
echo "dev/: ok; next: yavih bench prepare intphys2019 03"
