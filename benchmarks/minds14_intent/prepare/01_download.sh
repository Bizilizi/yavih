#!/usr/bin/env bash
# MInDS-14 step 1/3 — download PolyAI's original release archive, MInDS-14.zip, from the dataset's official
# Hugging Face repository at the pinned revision, and check its sha256. Public: no account, no agreement.
#
#   yavih bench prepare minds14_intent 01                 # root = $(yavih config get minds14_intent.media_root)
#   ROOT=/path/to/datasets/minds14 yavih bench prepare minds14_intent 01
#
# Size: 471 355 396 B (0.47 GB). The archive holds MInDS-14/audio.zip (the 8 168 wavs of 14 language varieties,
# deflated), MInDS-14/text.zip (one csv per language: filepath, text_asr, text_translated, intent), aux-en.csv and
# license.md. Step 02 extracts what the manifest reads. Re-running skips a file that already has the right sha256.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get minds14_intent.media_root)}"
REV=75900a7c6f93f014f25b50d16596a6da89add3a5
URL="https://huggingface.co/datasets/PolyAI/minds14/resolve/$REV/data/MInDS-14.zip"
SHA=595c040b4c5fba0cfa55138f4954ef68ee4d38bad2bb46d620feb75b40f476fc
mkdir -p "$ROOT"
dst="$ROOT/MInDS-14.zip"
if [ -f "$dst" ] && [ "$(sha256sum "$dst" | cut -d' ' -f1)" = "$SHA" ]; then
  echo "=== $dst already present with the pinned sha256 ==="
else
  echo "=== $(date -Is) downloading $URL -> $dst ==="
  curl -fSL --retry 5 --retry-delay 3 -o "$dst.part" "$URL"
  mv -f "$dst.part" "$dst"
fi
echo "$SHA  $dst" | sha256sum -c -
