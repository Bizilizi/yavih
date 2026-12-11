#!/usr/bin/env bash
# FSDKaggle2018 step 2/3 — extract the four zips of step 1 into the media root, keeping the official
# directory names the frozen manifest uses (FSDKaggle2018.audio_train/, FSDKaggle2018.audio_test/,
# FSDKaggle2018.meta/, FSDKaggle2018.doc/), then check the pinned metadata CSVs, the file counts and every
# WAV header (44.1 kHz, mono, PCM_16).
#
#   DL=/path/to/fsd18_kaggle_download bash 02_extract.sh
#   (defaults: DL=$(yavih config get data.root)/fsd18_kaggle_download, ROOT=$(yavih config get fsd18_kaggle.media_root))
#
# Expected result: 9 473 + 1 600 wav files, 6.41 GB, and the two metadata CSVs. Needs `unzip` and a python
# with soundfile (the yavih [media] extra has it).
set -euo pipefail
DL="${DL:-$(yavih config get data.root)/fsd18_kaggle_download}"
ROOT="${ROOT:-$(yavih config get fsd18_kaggle.media_root)}"
PY=${PY:-python}
mkdir -p "$ROOT"
for z in FSDKaggle2018.meta FSDKaggle2018.doc FSDKaggle2018.audio_test FSDKaggle2018.audio_train; do
  echo "=== $(date -Is) extracting $z.zip ==="
  unzip -q -o "$DL/$z.zip" -d "$ROOT"
done

# The metadata the manifest is frozen from, byte for byte.
echo "02303c4fdf01ad8b35059b0cda9bbbd016fba1f083c18efaf6cb4a1409af7752  $ROOT/FSDKaggle2018.meta/train_post_competition.csv" | sha256sum -c -
echo "88ba09afc1b92e866584f3c8d69531098126e707f41bea094c1642bd32eca587  $ROOT/FSDKaggle2018.meta/test_post_competition_scoring_clips.csv" | sha256sum -c -

"$PY" -I - "$ROOT" <<'PY'
import collections, os, sys
import soundfile as sf
root = sys.argv[1]
want = {"FSDKaggle2018.audio_train": 9473, "FSDKaggle2018.audio_test": 1600}
for d, n in want.items():
    names = [x for x in os.listdir(os.path.join(root, d)) if x.endswith(".wav")]
    c = collections.Counter()
    for x in names:
        i = sf.info(os.path.join(root, d, x))
        c[(i.samplerate, i.channels, i.subtype)] += 1
    print(d, len(names), dict(c))
    assert len(names) == n, f"{d}: {len(names)} wavs, expected {n}"
    assert c == {(44100, 1, "PCM_16"): n}, f"{d}: every wav must be 44.1 kHz, mono, PCM_16"
PY
echo "=== $(date -Is) EXTRACTED: 9 473 train + 1 600 test wavs under $ROOT ==="
