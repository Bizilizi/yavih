#!/usr/bin/env bash
# VoxLingua107 step 2/3 — verify the staged wavs: the 972 the manifest lists are present, every one is a 16 kHz mono
# PCM_16 RIFF wav (the facts input_contract.info promises: sample_rate 16000, channels 1; the length varies), and the
# digest of the whole audio tree matches the one pinned in benchmark.yaml (source.sha256["dev.sha256sum"]).
#
#   yavih bench prepare voxlingua107 02     # root = $(yavih config get voxlingua107.media_root); ROOT=/path overrides
#
# The digest is the sha256 of `cd $ROOT && export LC_ALL=C && sha256sum <the manifest's rel_path, sorted>`; the file
# list is the manifest's, so the wavs of the other 23 dev languages never enter it. Needs python with soundfile (the
# yavih [media] extra). Reading 0.3 GB takes a minute or two on a network file system.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get voxlingua107.media_root)}"
PY=${PY:-python}
FOLDER="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
zcat "$FOLDER/manifest.csv.gz" | tail -n +2 | cut -d, -f4 | LC_ALL=C sort > "$work/rels"
[ "$(wc -l < "$work/rels")" -eq 972 ] || { echo "FAIL: the manifest lists $(wc -l < "$work/rels") clips, expected 972" >&2; exit 1; }
"$PY" -I - "$ROOT" "$work/rels" <<'PY'
import collections, os, sys
import soundfile as sf
root, rels = sys.argv[1], [n.strip() for n in open(sys.argv[2]) if n.strip()]
missing = [r for r in rels if not os.path.isfile(os.path.join(root, r))]
assert not missing, f"{len(missing)} wavs missing under {root} (e.g. {missing[:2]}): run step 01"
c, frames = collections.Counter(), []
for r in rels:
    i = sf.info(os.path.join(root, r))
    c[(i.samplerate, i.channels, i.subtype, i.format)] += 1
    frames.append(i.frames)
print(dict(c), f"frames min {min(frames)} max {max(frames)} total {sum(frames)}")
assert c == {(16000, 1, "PCM_16", "WAV"): 972}, "every VoxLingua107 dev wav must be a 16 kHz mono PCM_16 WAV"
PY
digest=$(cd "$ROOT" && export LC_ALL=C && xargs sha256sum < "$work/rels" | sha256sum | cut -d' ' -f1)
want=a0e84f10be781a6f1f36394737cc0f88e3c9aa87af1355ddc4f4d28aea6b0df8
[ "$digest" = "$want" ] || { echo "FAIL: audio tree digest $digest != $want" >&2; exit 1; }
echo "=== OK: 972 wavs, headers and audio digest match ==="
