#!/usr/bin/env bash
# ucf101 step 2/3 — unpack the split lists and the clips into the media root and check the extracted trees.
#
#   yavih bench prepare ucf101 02                         # in $(yavih config get ucf101.media_root)
#   ROOT=/path/to/datasets/ucf101 yavih bench prepare ucf101 02
#   KEEP_ARCHIVE=0 yavih bench prepare ucf101 02          # delete the 6.9 GB RAR once the tree checks out
#
# Layout after this step (what benchmark.yaml `data.roots.media_root` describes):
#   <ROOT>/UCF-101/<Class>/v_<Class>_g<GG>_c<CC>.avi     13 320 files (7 193 326 396 B) in 101 class directories
#   <ROOT>/ucfTrainTestlist/{classInd,trainlist01,trainlist02,trainlist03,testlist01,testlist02,testlist03}.txt
# The RAR is unpacked with the first of unrar, bsdtar (libarchive) or 7z with its RAR codec found on PATH (Python has no RAR reader);
# the zip with Python's zipfile. The check: the number of avi files and the digest of the tree, sha256 of
# `cd UCF-101 && export LC_ALL=C && sha256sum */*.avi` (one line per file in C-locale order), which reads ~7.2 GB.
# Set VERIFY_DIGEST=0 to skip the digest (the count and step 03's presence check still run).
set -euo pipefail
ROOT="${ROOT:-$(yavih config get ucf101.media_root)}"
PY=${PY:-python}
KEEP_ARCHIVE="${KEEP_ARCHIVE:-1}"
VERIFY_DIGEST="${VERIFY_DIGEST:-1}"
WANT_FILES=13320
WANT_DIGEST=1156d93fbe7919d27906572a532c7eff990865581022fda5a9cb96e4bf34c041
cd "$ROOT"

[ -f UCF101TrainTestSplits-RecognitionTask.zip ] || { echo "FAIL: $ROOT/UCF101TrainTestSplits-RecognitionTask.zip missing: run step 01 first" >&2; exit 1; }
"$PY" -m zipfile -e UCF101TrainTestSplits-RecognitionTask.zip .
echo "=== ucfTrainTestlist/: $(ls ucfTrainTestlist | tr '\n' ' ')"

count() { find UCF-101 -mindepth 2 -maxdepth 2 -name '*.avi' -type f ! -empty 2>/dev/null | wc -l; }
if [ -d UCF-101 ] && [ "$(count)" -eq "$WANT_FILES" ]; then
  echo "=== UCF-101/ already holds $WANT_FILES avi files; not extracting again"
else
  [ -f UCF101.rar ] || { echo "FAIL: $ROOT/UCF101.rar missing: run step 01 first" >&2; exit 1; }
  echo "=== $(date -Is) extracting UCF101.rar -> $ROOT/UCF-101"
  if command -v unrar >/dev/null; then unrar x -o+ -idq UCF101.rar ./
  elif command -v bsdtar >/dev/null; then bsdtar -xf UCF101.rar
  elif command -v 7z >/dev/null; then 7z x -y -bd UCF101.rar >/dev/null || { echo "FAIL: 7z could not unpack UCF101.rar: it needs its RAR codec (Debian/Ubuntu: the p7zip-rar package next to p7zip-full). Install it, or unrar or bsdtar, and rerun this step" >&2; exit 1; }
  else echo "FAIL: no RAR extractor: install unrar, bsdtar (libarchive-tools) or 7z with its RAR codec (p7zip-full and p7zip-rar)" >&2; exit 1
  fi
fi
n=$(count)
[ "$n" -eq "$WANT_FILES" ] || { echo "FAIL: $n non-empty avi files under $ROOT/UCF-101, expected $WANT_FILES" >&2; exit 1; }
echo "=== $n avi files"
if [ "$VERIFY_DIGEST" = 1 ]; then
  digest=$(cd UCF-101 && export LC_ALL=C && sha256sum -- */*.avi | sha256sum | cut -d' ' -f1)
  [ "$digest" = "$WANT_DIGEST" ] || { echo "FAIL: UCF-101/ tree digest $digest != $WANT_DIGEST" >&2; exit 1; }
  echo "=== UCF-101/ tree digest ok ($digest)"
fi
if [ "$KEEP_ARCHIVE" = 0 ]; then rm -f UCF101.rar; echo "=== RAR deleted (KEEP_ARCHIVE=0)"; fi
echo "=== $(date -Is) OK: $ROOT/UCF-101 and $ROOT/ucfTrainTestlist staged; next: yavih bench prepare ucf101 03"
