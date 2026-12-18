#!/usr/bin/env bash
# Gunshot Triangulation step 1/3 — download the four raw recordings of the dataset's Zenodo record (3997406,
# DOI 10.5061/dryad.wm37pvmkc, CC0, no account) with its readme.txt and create_data.m, and HEAR 2021's own build of
# the task (Zenodo record 6332517, CC BY 4.0), whose fold files the manifest is frozen from; check every file
# against Zenodo's md5 and the pinned sha256.
#
#   yavih bench prepare gunshot_triangulation 01                 # root = $(yavih config get gunshot_triangulation.media_root)
#   ROOT=/path/to/datasets/gunshot_triangulation yavih bench prepare gunshot_triangulation 01
#
# Size: the four wavs are 751 367 480 B (0.75 GB: one long 48 kHz mono PCM_16 recording per iPod Touch, about
# 30 to 35 min each), HEAR's archive 8 065 368 B. Re-running skips every file already present with its sha256.
# Zenodo answers 403 after a few requests from one address in a short time; rerun later, or from a machine with
# another address (the same Zenodo URLs; put the files where this step writes them and it skips the download).
# Layout written: $ROOT/raw/{mic1raw,mic2raw16b,mic3raw,mic4raw}.wav, $ROOT/raw/readme.txt, $ROOT/raw/create_data.m,
# $ROOT/hear/hear2021-gunshot_triangulation-v1.0-full-48000.tar.gz. Step 02 cuts the 88 clips from raw/.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get gunshot_triangulation.media_root)}"

# name  subdir  record  bytes  md5 (Zenodo's listing; for the wavs also hear-preprocess's task config)  sha256
FILES="
mic1raw.wav raw 3997406 202129486 e2f4acad742278c973e9c190fee03b5f ae1b102e15d074d4644dbee35a8529060a9ea906fdd0f985bc11eb4473e2f265
mic2raw16b.wav raw 3997406 195392590 184d888f457f331f592eeb4ee5fa12e2 04c7d0e6a78cea9e8930582bb677bb3f9f2e1096dbfbca0dd747b89e8424e723
mic3raw.wav raw 3997406 181655630 db2ffa4fdf8b42b98c208670f4578b4b e20e3610972ea17bdd555e10ce5602ccd61c0b8f290c8e6eb24fb0622f8d718e
mic4raw.wav raw 3997406 172189774 571da84eecf397bf0356a24400769ced 3ed11574a456958d8f25afdf317abe7b81006fee416f3a47b06b75d679ae087b
readme.txt raw 3997406 4084 0c061fd38e0198cfc7f8527a52b257f7 ae4669742a141b073cc60957bfa5dbe27eb8b1e7f72499eb63fc8df0a88dfd7b
create_data.m raw 3997406 1918 5ad472c8923c97ae530a1ba66eb658b7 66ce9cba8d598406707e22bcec7ee266aff56b99e97a127c413d6c5762ee3bba
hear2021-gunshot_triangulation-v1.0-full-48000.tar.gz hear 6332517 8065368 44da3ab63bd0eb24fcbb93fe70495c12 b0f20608b398c3d4d3e14329b5a453bc838909888eac131ecd170deba505b651
"

echo "$FILES" | while read -r name sub rec bytes md5 sha; do
  [ -n "$name" ] || continue
  dst="$ROOT/$sub/$name"
  mkdir -p "$ROOT/$sub"
  if [ -f "$dst" ] && [ "$(stat -L -c %s "$dst")" = "$bytes" ] && [ "$(sha256sum "$dst" | cut -d' ' -f1)" = "$sha" ]; then
    echo "=== $dst already present with the pinned sha256; skipping ==="
    continue
  fi
  url="https://zenodo.org/records/$rec/files/$name?download=1"
  echo "=== $(date -Is) downloading $url -> $dst ($bytes B) ==="
  curl -fSL --retry 5 --retry-delay 10 -o "$dst.part" "$url"
  mv -f "$dst.part" "$dst"
  [ "$(stat -L -c %s "$dst")" = "$bytes" ] || { echo "FAIL: $dst is $(stat -L -c %s "$dst") B, Zenodo lists $bytes" >&2; exit 1; }
  echo "$md5  $dst" | md5sum -c -
  echo "$sha  $dst" | sha256sum -c -
done
echo "=== $(date -Is) DONE: $(ls "$ROOT/raw" | wc -l) files in $ROOT/raw, $(ls "$ROOT/hear" | wc -l) in $ROOT/hear ==="
