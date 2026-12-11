#!/usr/bin/env bash
# UrbanSound8K step 1/3 — download the official release archive from Zenodo (record 1203745, v1.0.0, open
# access, no account or form) and extract it into the media root.
#
#   yavih bench prepare urbansound8k 01                      # media root: $(yavih config get urbansound8k.media_root)
#   ROOT=/path/to/datasets/urbansound8k yavih bench prepare urbansound8k 01
#   ARCHIVE=/path/to/UrbanSound8K.tar.gz yavih bench prepare urbansound8k 01   # an archive already downloaded
#
# Size: UrbanSound8K.tar.gz is 6 023 741 708 B (md5 9aa69802bbf37fb986f71ec1483a196e, as Zenodo lists it); the
# extracted tree is about 7 GB (8 732 wavs in audio/fold1..fold10/, metadata/UrbanSound8K.csv, the README and the
# Freesound credits). The archive is kept at $ARCHIVE (default <root>/_archive/) and can be deleted once
# 02_verify.sh passes. Zenodo throttles one address after a few requests (HTTP 403 or 429): `curl -C -` resumes,
# so rerun the step later, or run it on another host that writes to the same storage.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get urbansound8k.media_root)}"
ARCHIVE="${ARCHIVE:-$ROOT/_archive/UrbanSound8K.tar.gz}"
URL="https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz?download=1"
MD5=9aa69802bbf37fb986f71ec1483a196e
SHA256=bac1d1b642484a411d26802dd515102ca9111de689ee8ad4fc5c3b07cb2c2293
BYTES=6023741708
META_SHA256=b207f7a53f9e5eb02a5dd71d58fb8b66c88c24c0637b926dc72d9d400a6a2354

if [ -f "$ROOT/metadata/UrbanSound8K.csv" ] && [ -d "$ROOT/audio/fold10" ]; then
  echo "=== $ROOT already holds metadata/UrbanSound8K.csv and audio/; skipping the download (run 02_verify.sh) ==="
else
  mkdir -p "$ROOT" "$(dirname "$ARCHIVE")"
  size=$(stat -c %s "$ARCHIVE" 2>/dev/null || echo 0)
  if [ "$size" -ne "$BYTES" ]; then
    echo "=== $(date -Is) downloading $URL -> $ARCHIVE ($size of $BYTES B present) ==="
    curl -fL --retry 5 --retry-delay 30 -C - -o "$ARCHIVE" "$URL"
  fi
  echo "$MD5  $ARCHIVE" | md5sum -c -
  echo "$SHA256  $ARCHIVE" | sha256sum -c -
  echo "=== $(date -Is) extracting into $ROOT ==="
  # the archive's top directory is UrbanSound8K/; macOS .DS_Store files are left out
  tar -xzf "$ARCHIVE" -C "$ROOT" --strip-components=1 --exclude='.DS_Store' --no-same-owner --no-same-permissions
  echo "=== $(date -Is) EXTRACTED $(find "$ROOT/audio" -name '*.wav' | wc -l) wavs ==="
fi

echo "$META_SHA256  $ROOT/metadata/UrbanSound8K.csv" | sha256sum -c -
