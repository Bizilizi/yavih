#!/usr/bin/env bash
# Beijing Opera step 1/3 — download the Beijing Opera Percussion Instrument Dataset 1.0 archive from its Zenodo record
# (10.5281/zenodo.1285212, CC BY 4.0, no account), check it against Zenodo's md5 and the pinned sha256, and unpack the
# 236 wavs and _readme_and_license.txt.
#
#   yavih bench prepare beijing_opera 01                 # root = $(yavih config get beijing_opera.media_root)
#   ROOT=/path/to/datasets/beijing_opera yavih bench prepare beijing_opera 01
#
# Size: the archive is 33 024 594 B (0.03 GB); unpacked, the 236 wavs are 69 359 512 B (0.07 GB). The archive stays
# next to them: make_manifest.py reads its file list. Re-running skips the download when the archive is present with
# the right sha256, and every member already unpacked with the archive's size and CRC.
# Zenodo answers 403 after a few requests from one address in a short time; rerun later, or from a machine with
# another address (the same Zenodo URL; put the file at $ROOT/beijing_opera_percussion_instrument_1.0.zip and step 01
# skips the download).
# Layout written: $ROOT/beijing_opera_percussion_instrument_1.0.zip and
# $ROOT/beijing_opera_percussion_instrument_1.0/{<freesound id>__ajaysm__<class>-<n>.wav, _readme_and_license.txt}.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get beijing_opera.media_root)}"
PY=${PY:-python}
URL="https://zenodo.org/records/1285212/files/beijing_opera_percussion_instrument_1.0.zip?download=1"
ZIP="$ROOT/beijing_opera_percussion_instrument_1.0.zip"
MD5=51dc70d02a06b9d96befadf320a6996f       # Zenodo's listing, and hear-preprocess's beijing_opera task config
SHA256=c92f92e516bd8b5fa0234b6bd61c7b4edf88c0f4e15d01bc7e3ae89ba1d52d42
BYTES=33024594

mkdir -p "$ROOT"
if [ -f "$ZIP" ] && [ "$(stat -L -c %s "$ZIP")" = "$BYTES" ] && [ "$(sha256sum "$ZIP" | cut -d' ' -f1)" = "$SHA256" ]; then
  echo "=== $ZIP already present with the pinned sha256; skipping the download ==="
else
  echo "=== $(date -Is) downloading $URL -> $ZIP (0.03 GB) ==="
  curl -fSL --retry 5 --retry-delay 10 -o "$ZIP.part" "$URL"
  mv -f "$ZIP.part" "$ZIP"
fi
echo "$MD5  $ZIP" | md5sum -c -
echo "$SHA256  $ZIP" | sha256sum -c -

"$PY" -I - "$ZIP" "$ROOT" <<'PY'
import os, sys, zipfile, zlib
zpath, root = sys.argv[1], sys.argv[2]
top = "beijing_opera_percussion_instrument_1.0/"
def crc(path):
    c = 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            c = zlib.crc32(chunk, c)
    return c & 0xFFFFFFFF
n_new = n_kept = 0
with zipfile.ZipFile(zpath) as z:
    members = [i for i in z.infolist() if not i.is_dir() and i.filename.startswith(top) and i.filename.count("/") == 1]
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
print(f"=== unpacked {n_new} members, {n_kept} already in place: {wavs} wavs and _readme_and_license.txt ===")
assert wavs == 236 and len(members) == 237, (wavs, len(members))
PY
echo "=== $(date -Is) DONE: $(find "$ROOT/beijing_opera_percussion_instrument_1.0" -maxdepth 1 -name '*.wav' | wc -l) wavs in $ROOT/beijing_opera_percussion_instrument_1.0 ==="
