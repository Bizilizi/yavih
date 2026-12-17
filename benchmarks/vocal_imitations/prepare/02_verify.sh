#!/usr/bin/env bash
# Vocal Imitations step 2/3 — verify the staged wavs: the 5 601 the manifest lists are present, every one is a mono
# PCM_16 RIFF wav at 8, 44.1, 48 or 192 kHz (the facts input_contract.info promises; rate and length vary per clip),
# and the digest of the whole audio tree matches the one pinned in benchmark.yaml (source.sha256["included.sha256sum"]).
#
#   yavih bench prepare vocal_imitations 02     # root = $(yavih config get vocal_imitations.media_root); ROOT=/path overrides
#
# The digest is the sha256 of `cd $ROOT && export LC_ALL=C && sha256sum <the manifest's rel_path, sorted>`
# (included/<clip_id>.wav); the file list is the manifest's, so the excluded imitations and the original recordings
# never enter it. Needs python with soundfile (the yavih [media] extra). Reading 3.4 GB takes
# a few minutes on a network file system.
set -euo pipefail
ROOT="${ROOT:-$(yavih config get vocal_imitations.media_root)}"
PY=${PY:-python}
FOLDER="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$PY" -I -c '
import csv, gzip, io, sys
rows = csv.DictReader(io.StringIO(gzip.decompress(open(sys.argv[1], "rb").read()).decode("utf-8")))
print("\n".join(r["rel_path"] for r in rows))' "$FOLDER/manifest.csv.gz" | LC_ALL=C sort > "$work/rels"
[ "$(wc -l < "$work/rels")" -eq 5601 ] || { echo "FAIL: the manifest lists $(wc -l < "$work/rels") clips, expected 5601" >&2; exit 1; }
"$PY" -I - "$ROOT" "$work/rels" <<'PY'
import collections, os, sys
import soundfile as sf
root, rels = sys.argv[1], [n.rstrip("\n") for n in open(sys.argv[2], encoding="utf-8") if n.strip()]
missing = [r for r in rels if not os.path.isfile(os.path.join(root, r))]
assert not missing, f"{len(missing)} wavs missing under {root} (e.g. {missing[:2]}): run step 01"
c, secs = collections.Counter(), []
for r in rels:
    i = sf.info(os.path.join(root, r))
    c[(i.samplerate, i.channels, i.subtype, i.format)] += 1
    secs.append(i.frames / i.samplerate)
print(dict(c), f"seconds min {min(secs):.3f} max {max(secs):.3f} total {sum(secs):.1f}")
assert c == {(48000, 1, "PCM_16", "WAV"): 3944, (44100, 1, "PCM_16", "WAV"): 1456,
             (192000, 1, "PCM_16", "WAV"): 197, (8000, 1, "PCM_16", "WAV"): 4}, "unexpected wav headers"
PY
digest=$(cd "$ROOT" && export LC_ALL=C && tr '\n' '\0' < "$work/rels" | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
want=ec8a23a2e2a81c92cda435cf48ff9b37b3db8380aa8c51bf8308bb0e4fc37fcd
[ "$digest" = "$want" ] || { echo "FAIL: audio tree digest $digest != $want" >&2; exit 1; }
echo "=== OK: 5601 wavs, headers and audio digest match ==="
