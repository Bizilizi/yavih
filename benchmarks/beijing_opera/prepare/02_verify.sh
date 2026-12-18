#!/usr/bin/env bash
# Beijing Opera step 2/3 — verify the unpacked files against the archive: each of the 236 wavs the archive lists (and
# _readme_and_license.txt) is present with the archive's size and CRC-32, every wav is a 44.1 kHz mono 32-bit float
# RIFF wav (the facts input_contract.info promises), and the digest of the whole audio tree matches the pinned one.
#
#   yavih bench prepare beijing_opera 02     # $(yavih config get beijing_opera.media_root); ROOT=/path overrides
#
# The digest is the sha256 of `cd beijing_opera_percussion_instrument_1.0 && export LC_ALL=C && sha256sum <the 236
# wav names, sorted>` (benchmark.yaml source.sha256["wav.sha256sum"]). Needs python with soundfile (the yavih
# [media] extra).
set -euo pipefail
ROOT="${ROOT:-$(yavih config get beijing_opera.media_root)}"
PY=${PY:-python}
ZIP="$ROOT/beijing_opera_percussion_instrument_1.0.zip"
echo "c92f92e516bd8b5fa0234b6bd61c7b4edf88c0f4e15d01bc7e3ae89ba1d52d42  $ZIP" | sha256sum -c -
"$PY" -I - "$ZIP" "$ROOT" <<'PY'
import collections, os, sys, zipfile, zlib
import soundfile as sf
zpath, root = sys.argv[1], sys.argv[2]
top = "beijing_opera_percussion_instrument_1.0/"
bad, heads = [], collections.Counter()
with zipfile.ZipFile(zpath) as z:
    members = [i for i in z.infolist() if not i.is_dir() and i.filename.startswith(top) and i.filename.count("/") == 1]
for info in members:
    p = os.path.join(root, info.filename)
    if not os.path.isfile(p) or os.path.getsize(p) != info.file_size:
        bad.append(info.filename); continue
    c = 0
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            c = zlib.crc32(chunk, c)
    if (c & 0xFFFFFFFF) != info.CRC:
        bad.append(info.filename); continue
    if p.endswith(".wav"):
        i = sf.info(p)
        heads[(i.samplerate, i.channels, i.subtype, i.format)] += 1
print(f"{len(members)} members checked; header facts {dict(heads)}")
assert not bad, f"{len(bad)} members missing or differing from the archive, e.g. {bad[:3]}: rerun step 01"
assert heads == {(44100, 1, "FLOAT", "WAV"): 236}, "every Beijing Opera wav must be a 44.1 kHz mono 32-bit float WAV"
PY
digest=$(cd "$ROOT/beijing_opera_percussion_instrument_1.0" && export LC_ALL=C && find . -maxdepth 1 -name '*.wav' -printf '%f\n' | sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
want=c6aee3cf3cb4d72ce49a9fa43a6469e5cbb09a90ae8b60640ffee7691aeb6f5e
[ "$digest" = "$want" ] || { echo "FAIL: audio tree digest $digest != $want" >&2; exit 1; }
echo "=== OK: 236 wavs and the readme match the archive; headers and the audio digest match ==="
