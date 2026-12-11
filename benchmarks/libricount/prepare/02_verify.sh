#!/usr/bin/env bash
# LibriCount step 2/3 — verify the unpacked files against the archive: each of the 5 720 wavs and 5 720 jsons the
# archive lists is present with the archive's size and CRC-32, every wav is a 16 kHz mono PCM_16 RIFF wav of
# exactly 80 000 samples (5.0 s; the facts input_contract.info promises), and the digest of the whole audio tree
# matches the pinned one.
#
#   yavih bench prepare libricount 02     # $(yavih config get libricount.media_root); ROOT=/path overrides
#
# The digest is the sha256 of `cd test && export LC_ALL=C && sha256sum <the 5 720 wav names, sorted>`
# (benchmark.yaml source.sha256["test.wav.sha256sum"]). Needs python with soundfile (the yavih [media] extra).
# Reading 0.92 GB takes a few minutes on a network file system.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get libricount.media_root)}"
PY=${PY:-python}
ZIP="$ROOT/LibriCount10-0dB.zip"
echo "b48ccb615800c870472fe24013b9506270a558d533da5394998afa055f7dda0e  $ZIP" | sha256sum -c -
"$PY" -I - "$ZIP" "$ROOT" <<'PY'
import collections, os, sys, zipfile, zlib
import soundfile as sf
zpath, root = sys.argv[1], sys.argv[2]
bad, heads = [], collections.Counter()
with zipfile.ZipFile(zpath) as z:
    members = [i for i in z.infolist() if not i.is_dir() and i.filename.startswith("test/")]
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
        heads[(i.samplerate, i.channels, i.subtype, i.format, i.frames)] += 1
print(f"{len(members)} members checked; header facts {dict(heads)}")
assert not bad, f"{len(bad)} members missing or differing from the archive, e.g. {bad[:3]}: rerun step 01"
assert heads == {(16000, 1, "PCM_16", "WAV", 80000): 5720}, "every LibriCount wav must be a 5.0 s 16 kHz mono PCM_16 WAV"
PY
digest=$(cd "$ROOT/test" && export LC_ALL=C && find . -maxdepth 1 -name '*.wav' -printf '%f\n' | sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
want=642a6aa3263f01845014d5050879a72d88779d1ade1a70f32401a73e1b961aef
[ "$digest" = "$want" ] || { echo "FAIL: audio tree digest $digest != $want" >&2; exit 1; }
echo "=== OK: 5720 wavs and 5720 jsons match the archive; headers and the audio digest match ==="
