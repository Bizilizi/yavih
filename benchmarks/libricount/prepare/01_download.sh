#!/usr/bin/env bash
# LibriCount step 1/3 — download the LibriCount10 0dB archive from its Zenodo record (10.5281/zenodo.1216072,
# CC BY 4.0, no account), check it against Zenodo's md5 and the pinned sha256, and unpack the 5 720 wavs, their
# 5 720 annotation jsons and README.md. The macOS metadata of the archive (__MACOSX/) is not unpacked.
#
#   yavih bench prepare libricount 01                 # root = $(yavih config get libricount.media_root)
#   ROOT=/path/to/datasets/libricount yavih bench prepare libricount 01
#
# Size: the archive is 832 499 962 B (0.83 GB); unpacked, the wavs are 5 720 x 160 044 B (0.92 GB). The archive
# stays next to them: make_manifest.py reads its file list and annotations. Re-running skips the download when
# the archive is present with the right sha256, and every member already unpacked with the archive's size and CRC.
# Zenodo answers 403 after a few requests from one address in a short time; rerun later, or from a machine with
# another address (the same Zenodo URL; put the file at $ROOT/LibriCount10-0dB.zip and step 01 skips the download).
# Layout written: $ROOT/LibriCount10-0dB.zip, $ROOT/test/<count>_<6 hex>.wav and .json, $ROOT/README.md.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get libricount.media_root)}"
PY=${PY:-python}
URL="https://zenodo.org/records/1216072/files/LibriCount10-0dB.zip?download=1"
ZIP="$ROOT/LibriCount10-0dB.zip"
MD5=30c8f844dc59fa65d216d53db9dc37e2       # Zenodo's listing, and hear-preprocess's libricount task config
SHA256=b48ccb615800c870472fe24013b9506270a558d533da5394998afa055f7dda0e
BYTES=832499962

mkdir -p "$ROOT"
if [ -f "$ZIP" ] && [ "$(stat -L -c %s "$ZIP")" = "$BYTES" ] && [ "$(sha256sum "$ZIP" | cut -d' ' -f1)" = "$SHA256" ]; then
  echo "=== $ZIP already present with the pinned sha256; skipping the download ==="
else
  echo "=== $(date -Is) downloading $URL -> $ZIP (0.83 GB) ==="
  curl -fSL --retry 5 --retry-delay 10 -o "$ZIP.part" "$URL"
  mv -f "$ZIP.part" "$ZIP"
fi
echo "$MD5  $ZIP" | md5sum -c -
echo "$SHA256  $ZIP" | sha256sum -c -

"$PY" -I - "$ZIP" "$ROOT" <<'PY'
import os, sys, zipfile, zlib
zpath, root = sys.argv[1], sys.argv[2]
def crc(path):
    c = 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            c = zlib.crc32(chunk, c)
    return c & 0xFFFFFFFF
n_new = n_kept = 0
with zipfile.ZipFile(zpath) as z:
    members = [i for i in z.infolist() if not i.is_dir() and (i.filename == "README.md" or i.filename.startswith("test/"))]
    for info in members:
        dst = os.path.join(root, info.filename)
        if os.path.isfile(dst) and os.path.getsize(dst) == info.file_size and crc(dst) == info.CRC:
            n_kept += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with z.open(info) as src, open(dst + ".part", "wb") as out:
            while True:
                b = src.read(1 << 20)
                if not b:
                    break
                out.write(b)
        os.replace(dst + ".part", dst)
        n_new += 1
wavs = sum(1 for m in members if m.filename.endswith(".wav"))
jsons = sum(1 for m in members if m.filename.endswith(".json"))
print(f"=== unpacked {n_new} members, {n_kept} already in place: {wavs} wavs, {jsons} jsons, README.md ===")
assert (wavs, jsons) == (5720, 5720), (wavs, jsons)
PY
echo "=== $(date -Is) DONE: $(find "$ROOT/test" -maxdepth 1 -name '*.wav' | wc -l) wavs in $ROOT/test ==="
