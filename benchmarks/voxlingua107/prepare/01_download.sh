#!/usr/bin/env bash
# VoxLingua107 step 1/3 — download the development set `dev.zip` from the dataset's own page (TalTech), check it
# against the md5 HEAR 2021 pinned for it and the sha256 pinned here, and extract the wavs the manifest lists (the
# ten most frequent dev languages, 972 clips) into $ROOT/dev/<language>/<file>.wav. No account or agreement needed.
#
#   yavih bench prepare voxlingua107 01                 # root = $(yavih config get voxlingua107.media_root)
#   ROOT=/path/to/datasets/voxlingua107 yavih bench prepare voxlingua107 01
#   KEEP_ZIP=0 yavih bench prepare voxlingua107 01      # delete dev.zip after the extraction (default: keep it)
#
# The archive's member names are written to $ROOT/dev.zip.members (what `unzip -Z1 dev.zip` prints): step 03 derives
# the manifest from that list when dev.zip is gone.
#
# Size: dev.zip is 444 130 458 B (1 609 wavs of 33 languages); the 972 extracted wavs are 308 319 562 B (16 kHz
# mono PCM_16). Re-running skips the download when dev.zip already has the pinned sha256, and the extraction of
# every wav already present with the archive's size.
# Layout written: $ROOT/dev.zip, $ROOT/dev.zip.members, $ROOT/dev/<language>/<YouTube id>__U__S<n>---<start>-<end>.wav.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get voxlingua107.media_root)}"
FOLDER="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
PY=${PY:-python}
KEEP_ZIP="${KEEP_ZIP:-1}"
URL=https://cs.taltech.ee/staff/tanel.alumae/data/voxlingua107/dev.zip
MD5=07fbd4732c97f28c10ec8dcfed4f600e        # hear-preprocess vox_lingua_top10.py download_urls (HEAR 2021)
SHA256=54c352d2ecbcbc03a4bb24151750a287573a5c2738636387a2240700bb89d2d2
BYTES=444130458

mkdir -p "$ROOT"
ZIP="$ROOT/dev.zip"
if [ -f "$ZIP" ] && [ "$(sha256sum "$ZIP" | cut -d' ' -f1)" = "$SHA256" ]; then
  echo "=== $ZIP already has the pinned sha256; skipping the download ==="
else
  echo "=== $(date -Is) downloading $URL ($BYTES B) ==="
  curl -fSL --retry 5 --retry-delay 3 -o "$ZIP.part" "$URL"
  mv -f "$ZIP.part" "$ZIP"
fi
[ "$(stat -L -c %s "$ZIP")" = "$BYTES" ] || { echo "FAIL: $ZIP is $(stat -L -c %s "$ZIP") B, expected $BYTES" >&2; exit 1; }
echo "$MD5  $ZIP" | md5sum -c -
echo "$SHA256  $ZIP" | sha256sum -c -

echo "=== $(date -Is) extracting the manifest's wavs into $ROOT/dev ==="
"$PY" -I - "$ZIP" "$ROOT" "$FOLDER/manifest.csv.gz" <<'PY'
import csv, gzip, io, os, shutil, sys, zipfile
zpath, root, manifest = sys.argv[1:4]
rows = list(csv.DictReader(io.StringIO(gzip.decompress(open(manifest, "rb").read()).decode("utf-8"))))
want = [r["rel_path"] for r in rows]
assert len(want) == 972 and all(p.startswith("dev/") for p in want), (len(want), want[:3])
written = skipped = 0
with zipfile.ZipFile(zpath) as z:
    infos = {i.filename: i for i in z.infolist()}
    # the member names in archive order, one per line: step 03 reads them when dev.zip was deleted (KEEP_ZIP=0)
    with open(os.path.join(root, "dev.zip.members.part"), "w", encoding="utf-8", newline="\n") as out:
        out.write("".join(f"{n}\n" for n in z.namelist()))
    os.replace(os.path.join(root, "dev.zip.members.part"), os.path.join(root, "dev.zip.members"))
    for rel in want:
        info = infos[rel[len("dev/"):]]   # the archive's members are <language>/<file>.wav
        dst = os.path.join(root, rel)
        if os.path.isfile(dst) and os.path.getsize(dst) == info.file_size:
            skipped += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with z.open(info) as src, open(dst + ".part", "wb") as out:   # zipfile checks the CRC-32 on read
            shutil.copyfileobj(src, out)
        os.replace(dst + ".part", dst)
        written += 1
print(f"extracted {written}, already present {skipped}, of {len(want)} wavs")
PY
if [ "$KEEP_ZIP" != 1 ]; then rm -f "$ZIP"; echo "removed $ZIP (KEEP_ZIP=$KEEP_ZIP)"; fi
echo "=== $(date -Is) DONE: $(find "$ROOT/dev" -type f -name '*.wav' | wc -l) wavs under $ROOT/dev ($(du -sh "$ROOT/dev" | cut -f1)) ==="
