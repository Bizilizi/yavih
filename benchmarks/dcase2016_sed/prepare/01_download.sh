#!/usr/bin/env bash
# dcase2016_sed step 1/3: download the two public DCASE 2016 task 2 archives the challenge page links
# (archive.org items of the task organisers, QMUL) and check them against the pinned sha256 (and the md5 that
# HEAR's hear-preprocess pins for the same URLs). No account, no agreement.
#
#   yavih bench prepare dcase2016_sed 01                    # root = $(yavih config get dcase2016_sed.media_root)
#   ROOT=/path/to/datasets/dcase2016_sed yavih bench prepare dcase2016_sed 01
#
# Size: 125 MB (dcase2016_task2_train_dev.zip: 18 development mixtures + 220 isolated training samples, which
# the protocol does not read) + 329 MB (dcase2016_task2_test_public.zip: 54 mixtures). Re-running skips an archive
# already present with the right sha256. Layout written: $ROOT/downloads/<archive>.zip.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get dcase2016_sed.media_root)}"
mkdir -p "$ROOT/downloads"

fetch() {   # $1 url, $2 file name, $3 sha256, $4 md5
  local dst="$ROOT/downloads/$2"
  if [ -f "$dst" ] && [ "$(sha256sum "$dst" | cut -d' ' -f1)" = "$3" ]; then
    echo "=== $2 already staged ==="
  else
    echo "=== $(date -Is) downloading $1 ==="
    curl -fsSL --retry 5 --retry-delay 5 -o "$dst.part" "$1"
    mv -f "$dst.part" "$dst"
  fi
  echo "$3  $dst" | sha256sum -c -
  echo "$4  $dst" | md5sum -c -
}
fetch https://archive.org/download/dcase2016_task2_train_dev/dcase2016_task2_train_dev.zip dcase2016_task2_train_dev.zip \
  789563e5631974cfa4d219cc7978f0059587e13b7fb84d4eb95ae1a8da7fece1 4e1b5e8887159193e8624dec801eb9e7
fetch https://archive.org/download/dcase2016_task2_test_public/dcase2016_task2_test_public.zip dcase2016_task2_test_public.zip \
  615d930026cf89de695057f9a9e48d77c07325059daf742c3dcc2ab780d0af8f ac98768b39a08fc0c6c2ddd15a981dd7
echo "=== $(date -Is) DONE: both archives staged under $ROOT/downloads ==="
