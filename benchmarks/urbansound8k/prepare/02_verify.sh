#!/usr/bin/env bash
# UrbanSound8K step 2/3 — verify the extracted tree: 8 732 wavs in the ten official fold directories, every one
# readable by libsndfile (soundfile), none longer than 4.05 s (the authors cut slices of at most 4 s; 8 ADPCM-coded
# clips run 8 to 37 ms over), and the pinned digest of the whole audio tree.
#
#   yavih bench prepare urbansound8k 02   # the tree at $(yavih config get urbansound8k.media_root)
#   ROOT=/path/to/datasets/urbansound8k yavih bench prepare urbansound8k 02
#   YAVIH_DATA__URBANSOUND8K__MEDIA_ROOT=/path/to/datasets/urbansound8k PY=python yavih bench prepare urbansound8k 02
#
# The clips keep the format of their Freesound originals, so the header census (sample rate, channels, sample
# format) is printed, not asserted per value; its totals are. The digest is sha256 of
# `cd audio && export LC_ALL=C && sha256sum fold*/*.wav` (8 732 lines, C-locale glob order; the export must
# precede the glob, which the calling shell expands under its own LC_COLLATE; benchmark.yaml
# source.sha256["audio.sha256sum"]). Reading about 7 GB takes several minutes on a network file system. Needs a
# python with soundfile (the yavih [media] extra has it).
set -euo pipefail
ROOT="${ROOT:-$(yavih config get urbansound8k.media_root)}"
PY=${PY:-python}
n=$(find "$ROOT/audio" -mindepth 2 -maxdepth 2 -name '*.wav' | wc -l)
[ "$n" -eq 8732 ] || { echo "FAIL: $n wavs under $ROOT/audio/fold*/, expected 8732" >&2; exit 1; }
"$PY" -I - "$ROOT/audio" <<'PY'
import collections, os, sys
import soundfile as sf
root = sys.argv[1]
want = {"1": 873, "2": 888, "3": 925, "4": 990, "5": 936, "6": 823, "7": 838, "8": 806, "9": 816, "10": 837}
per_fold, census, bad, longest, over4 = collections.Counter(), collections.Counter(), [], 0.0, 0
for f in want:
    d = os.path.join(root, f"fold{f}")
    for n in sorted(os.listdir(d)):
        if not n.endswith(".wav"):
            continue
        per_fold[f] += 1
        try:
            i = sf.info(os.path.join(d, n))
        except Exception as e:  # noqa: BLE001 - every file must open; report all that do not
            bad.append(f"fold{f}/{n}: {e}")
            continue
        census[(i.samplerate, i.channels, i.subtype)] += 1
        longest = max(longest, i.frames / i.samplerate)
        over4 += i.frames > 4 * i.samplerate
for k, v in sorted(census.items()):
    print(f"{k[0]:>6} Hz  {k[1]} ch  {k[2]:<10} {v}")
print(f"longest clip {longest:.4f} s; {over4} clips longer than 4 s")
assert dict(per_fold) == want, f"fold sizes {dict(per_fold)} != {want}"
assert not bad, "unreadable wavs:\n" + "\n".join(bad)
assert longest <= 4.05 and over4 == 8, f"longest clip {longest} s, {over4} clips over 4 s (expected at most 4.05 s and 8)"
PY
digest=$(cd "$ROOT/audio" && export LC_ALL=C && sha256sum fold*/*.wav | sha256sum | cut -d' ' -f1)
want=e4be565c035d7ffffb02370431797144db8a5ead5ae8b497aded2acbae2c6d10
[ "$digest" = "$want" ] || { echo "FAIL: audio tree digest $digest != $want" >&2; exit 1; }
echo "=== OK: 8732 wavs, every header readable, audio digest matches ==="
