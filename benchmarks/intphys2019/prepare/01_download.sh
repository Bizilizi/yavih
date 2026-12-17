#!/usr/bin/env bash
# Download the IntPhys 2019 dev archive (CoML's own download server, anonymous HTTPS, no account) into
# <media_root>/raw/, resumably, and check its size, md5 (as the download page lists it) and sha256.
# 3 203 229 667 bytes. Usage: yavih bench prepare intphys2019 01   (ROOT=<dir> overrides the media_root)
set -euo pipefail
ROOT="${ROOT:-$(yavih config get intphys2019.media_root)}"
URL="https://download-intphys.cognitive-ml.fr/dev.tar.gz"
BYTES=3203229667
MD5=6a72715007f2f3b0e9546bfa8d8fc39b
SHA256=441eebe09f6583a18dbcd9d2b6c6b5667c66bac99e3875622e0768dc22e16a0a
RAW="$ROOT/raw"
F="$RAW/dev.tar.gz"
mkdir -p "$RAW"
if [ -f "$F.ok" ] && [ "$(stat -c %s "$F")" = "$BYTES" ]; then
  echo "dev.tar.gz: verified earlier"; exit 0
fi
if [ ! -f "$F" ] || [ "$(stat -c %s "$F")" -lt "$BYTES" ]; then
  echo "dev.tar.gz: downloading ($BYTES bytes)"
  curl -fL --retry 10 --retry-delay 30 -C - -o "$F" "$URL"
fi
got="$(stat -c %s "$F")"
[ "$got" = "$BYTES" ] || { echo "dev.tar.gz: $got bytes, expected $BYTES (delete it and rerun)" >&2; exit 4; }
echo "$MD5  $F" | md5sum -c --quiet - || { echo "dev.tar.gz: md5 mismatch (delete it and rerun)" >&2; exit 4; }
echo "$SHA256  $F" | sha256sum -c --quiet - || { echo "dev.tar.gz: sha256 mismatch (delete it and rerun)" >&2; exit 4; }
touch "$F.ok"
echo "dev.tar.gz: ok; next: yavih bench prepare intphys2019 02"
