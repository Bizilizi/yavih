#!/usr/bin/env bash
# Vocal Imitations step 3/3 — re-freeze manifest.csv.gz + classes.csv (byte-identical to the committed files) from the
# archive's member list and vocal_imitations.txt, with the 5 601 staged wavs checked for presence and headers, then
# verify the staged media with yavih.
#
#   yavih bench prepare vocal_imitations 03               # media root = $(yavih config get vocal_imitations.media_root)
#   yavih bench prepare vocal_imitations 03 -- --check    # re-derive and compare, write nothing
#
# Needs what step 01 wrote: $ROOT/VocalImitationSet.members (the member names, digest-checked by make_manifest.py),
# $ROOT/vocal_imitations.txt (sha256-checked) and the wavs ($ROOT/included/<clip_id>.wav).
set -euo pipefail
FOLDER="${FOLDER:-$(cd "$(dirname "$0")/.." && pwd)}"
PY=${PY:-python}
MEDIA_ROOT="${ROOT:-$(yavih config get vocal_imitations.media_root)}"

"$PY" "$FOLDER/make_manifest.py" --media-root "$MEDIA_ROOT" "$@"
# sha256 is over the DECOMPRESSED manifest; compare the digest of the zcat stream.
got=$(zcat "$FOLDER/manifest.csv.gz" | sha256sum | cut -d' ' -f1)
[ "$got" = f5d2c11044b76adb9664e5af528085f9a5a950ea00a60de885d0cf5d9564beb0 ] || { echo "FAIL: manifest sha256 $got" >&2; exit 1; }
echo "manifest.csv (decompressed): OK"
echo "f5245dce58eb7f0a9c33c50c54b0285b94f7ea413a265cc5108145d603b072f4  $FOLDER/classes.csv" | sha256sum -c -
YAVIH_DATA__VOCAL_IMITATIONS__MEDIA_ROOT="$MEDIA_ROOT" yavih bench verify vocal_imitations --json
