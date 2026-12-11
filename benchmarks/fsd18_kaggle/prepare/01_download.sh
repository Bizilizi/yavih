#!/usr/bin/env bash
# FSDKaggle2018 step 1/3 — download the four files of Zenodo record 2552860 (FSDKaggle2018 v1.0,
# DOI 10.5281/zenodo.2552860) and check each against its Zenodo md5 and its pinned sha256
# (benchmark.yaml source.sha256). Plain HTTP, no account, no agreement; resumable.
#
#   DL=/path/to/fsd18_kaggle_download bash 01_download.sh     # the archives land in $DL (4.58 GB, 4 files)
#   (default DL: $(yavih config get data.root)/fsd18_kaggle_download)
#
# Keep the archives until step 2 has run; they are the reproducible source. Zenodo answers 403 or 429 to an
# address that sends many requests in a short time: wait, then run the step again (it resumes).
set -euo pipefail
DL="${DL:-$(yavih config get data.root)/fsd18_kaggle_download}"
BASE='https://zenodo.org/records/2552860/files'
mkdir -p "$DL"

get() { # get <filename> <md5> <sha256> <bytes>
  local f=$1 md5=$2 sha=$3 size=$4
  if [ -f "$DL/$f" ] && [ "$(stat -c %s "$DL/$f")" = "$size" ] && [ "$(md5sum "$DL/$f" | cut -d' ' -f1)" = "$md5" ]; then
    echo "=== $(date -Is) already here: $f ==="
  else
    echo "=== $(date -Is) downloading $f ($size B) ==="
    wget --continue --tries=10 --retry-connrefused --waitretry=30 -q --show-progress --progress=dot:giga \
      -O "$DL/$f" "$BASE/$f?download=1"
  fi
  local got; got=$(md5sum "$DL/$f" | cut -d' ' -f1)
  [ "$got" = "$md5" ] || { echo "FAIL md5 $f got=$got want=$md5" >&2; return 1; }
  echo "$sha  $DL/$f" | sha256sum -c -
}

get FSDKaggle2018.meta.zip        f16828ac8be0e5285b9175a12f90d784 4bac03c9408e2b2e585b31a1ba244d2627825a8fb78d94094358072386c1c39c 128508
get FSDKaggle2018.doc.zip         4f2d1ac88f33a62f9db3108b269ee1b7 d34a8ba173876941c54dcf80a7afcd2ac9038f5792051d8cdf63c26f6fde28ed 5938
get FSDKaggle2018.audio_test.zip  f85c8665c3fc39311ea1b748e194a81d 4e28db1505ba74122dfdb9ab5deef053915ff6b7bcf4c1bc23fc96019a021191 523294304
get FSDKaggle2018.audio_train.zip a8b47ff4b52022c178f88fa5c6f080d0 6fbd890a7425f37b55466b8e0642202324918600ba7de5dd351a9c9010991261 4057528787
echo "=== $(date -Is) DOWNLOAD_DONE in $DL ==="
